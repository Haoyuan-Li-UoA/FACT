#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Inclusion reason: run_pulse_clinical_fusion_ukb.py and
# run_pulse_clinical_fusion_external_community.py import parse_scores/SCORE_COLUMNS/
# PULSE_PATH from this module. It also independently implements the local
# (non-commercial) zero-shot VLM scoring path -- including PULSE-7B -- that
# produces the "PULSE-7B (ECG-only, zero-shot)" row of Table 1 and the
# "PULSE" bars of Figure 3 when run in its ECG-only mode.
# Checklist ref : 4.4 (this is the actual PULSE-7B zero-shot driver referred
#                 to by Table 1's comparison baseline).
# =============================================================================
"""Run deterministic, local zero-shot VLM scoring on a fixed ECG image cohort.

The model receives only a de-identified rendered ECG image.  One fixed prompt
requests three ordinal risk scores.  Scores are used for ranking metrics only;
they are not treated as calibrated probabilities.  The script never reads an
outcome label and supports append-only resume by eid.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE_DIR = (
    ROOT / "ecg-af-prognosis-AAAI-2027/experiments/baseline_cache/ukb_style4"
)
DEFAULT_OUT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/zero_shot_vlm"
PULSE_PATH = Path.home() / (
    ".cache/huggingface/hub/models--PULSE-ECG--PULSE-7B/"
    "snapshots/3b497b425ade2717f76ba0b14202823b83668011"
)
QWEN_PATH = Path.home() / (
    ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/"
    "snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
)

PROMPT_VERSION = "ihd_three_stage_image_only_v2"
PROMPT = (
    "Analyze only this 12-lead ECG image. Return three ordinal risk scores for "
    "ranking patients; they are not calibrated probabilities. Use the visible ECG "
    "features to distinguish lower- from higher-risk patients. Return exactly one "
    "JSON object, replace each INTEGER with an integer from 0 to 100, and give no "
    "explanation: "
    '{"t1_current_ihd": INTEGER, "t2_new_ihd_5y": INTEGER, '
    '"t3_death_5y_if_ihd": INTEGER}'
)
SCORE_COLUMNS = ["t1_current_ihd", "t2_new_ihd_5y", "t3_death_5y_if_ihd"]
OUTPUT_COLUMNS = [
    "eid", "image", "model", "prompt_version", *SCORE_COLUMNS,
    "parse_ok", "range_clipped", "raw_output"
]


def image_rows(image_dir: Path, limit: int) -> list[tuple[str, Path]]:
    """Return (id, path) pairs. UKB style4 cache files are named
    '<numeric eid>_<date>_...jpg' -- the leading eid is used as id. Community
    (external community) files are named '<ecg_id>.png' with no numeric prefix -- the
    full stem is used as id instead. Both id styles are plain strings so
    downstream code does not need to know which cohort it is looking at."""
    rows = []
    for path in sorted(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))):
        match = re.match(r"(\d+)_", path.name)
        row_id = match.group(1) if match else path.stem
        rows.append((row_id, path.resolve()))
    dedup = {}
    for row_id, path in rows:
        dedup.setdefault(row_id, path)
    result = sorted(dedup.items())
    return result[:limit] if limit > 0 else result


def parse_scores(text: str) -> dict:
    result = {key: None for key in SCORE_COLUMNS}
    clipped = False
    candidates = [text]
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if match:
        candidates.insert(0, match.group(0))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except Exception:
            continue
        for key in SCORE_COLUMNS:
            raw = value.get(key) if isinstance(value, dict) else None
            try:
                score = float(raw)
            except (TypeError, ValueError):
                score = None
            if score is not None:
                clipped = clipped or score < 0 or score > 100
                result[key] = min(100.0, max(0.0, score))
        if all(result[key] is not None for key in SCORE_COLUMNS):
            result["_range_clipped"] = clipped
            return result
    # Deterministic fallback for minor JSON-format violations.
    for key in SCORE_COLUMNS:
        match = re.search(rf'["\']?{re.escape(key)}["\']?\s*[:=]\s*(\d+(?:\.\d+)?)', text)
        if match:
            score = float(match.group(1))
            clipped = clipped or score < 0 or score > 100
            result[key] = min(100.0, max(0.0, score))
    result["_range_clipped"] = clipped
    return result


class QwenRunner:
    name = "Qwen2.5-VL-3B-Instruct"

    def __init__(self, model_path: Path):
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.process_vision_info = process_vision_info
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=True,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()

    def generate(self, paths: list[Path], max_new_tokens: int) -> list[str]:
        messages = [
            [{"role": "user", "content": [
                {"type": "image", "image": str(path)},
                {"type": "text", "text": PROMPT},
            ]}]
            for path in paths
        ]
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages
        ]
        images = []
        videos = []
        for message in messages:
            image_inputs, video_inputs = self.process_vision_info(message)
            images.extend(image_inputs or [])
            videos.extend(video_inputs or [])
        inputs = self.processor(
            text=texts,
            images=images or None,
            videos=videos or None,
            padding=True,
            return_tensors="pt",
        ).to("cuda:0")
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )


class PulseRunner:
    name = "PULSE-7B"

    def __init__(self, model_path: Path):
        pulse_root = ROOT / "PULSE/LLaVA"
        sys.path.insert(0, str(pulse_root))
        from llava.conversation import conv_templates
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.mm_utils import process_images, tokenizer_image_token
        from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
        from transformers import AutoTokenizer, CLIPImageProcessor

        self.process_images = process_images
        self.tokenizer_image_token = tokenizer_image_token
        self.image_token_index = IMAGE_TOKEN_INDEX
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True)
        # low_cpu_mem_usage=False avoids the meta-tensor loading failure in the
        # upstream PULSE helper when the fine-tuned vision tower is embedded in
        # the same sharded checkpoint.
        self.model = LlavaLlamaForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            low_cpu_mem_usage=False,
            torch_dtype=torch.float16,
        ).to("cuda:0").eval()
        vision_tower = self.model.get_vision_tower()
        if getattr(vision_tower, "image_processor", None) is None:
            vision_tower.image_processor = CLIPImageProcessor.from_pretrained(
                self.model.config.mm_vision_tower, local_files_only=True
            )
        self.image_processor = vision_tower.image_processor
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + PROMPT)
        conv.append_message(conv.roles[1], None)
        self.prompt = conv.get_prompt()

    def generate(self, paths: list[Path], max_new_tokens: int) -> list[str]:
        images = []
        sizes = []
        for path in paths:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                sizes.append(rgb.size)
                images.append(rgb.copy())
        image_tensor = self.process_images(images, self.image_processor, self.model.config)
        if isinstance(image_tensor, list):
            image_tensor = [x.to("cuda:0", dtype=torch.float16) for x in image_tensor]
        else:
            image_tensor = image_tensor.to("cuda:0", dtype=torch.float16)
        input_ids = self.tokenizer_image_token(
            self.prompt, self.tokenizer, self.image_token_index, return_tensors="pt"
        ).unsqueeze(0).to("cuda:0")
        input_ids = input_ids.repeat(len(paths), 1)
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids,
                images=image_tensor,
                image_sizes=sizes,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        # PULSE/LLaVA forwards multimodal inputs via ``inputs_embeds``; its
        # generate() return contains new tokens only (unlike decoder-only Qwen).
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen", "pulse"], required=True)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--eid-file", type=Path, default=None,
                        help="Optional CSV containing eid; inference is restricted to this fixed cohort")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--out-tag", default=None,
                        help="Override the output filename tag (default: prompt version). "
                        "Use a distinct tag when scoring a different cohort so files don't collide.")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.model}_{args.out_tag or PROMPT_VERSION}_predictions.csv"
    completed: set[str] = set()
    if out_path.exists() and not args.overwrite:
        completed = set(pd.read_csv(out_path, usecols=["eid"])["eid"].astype(str))
    mode = "w" if args.overwrite or not out_path.exists() else "a"

    rows = image_rows(args.image_dir, 0)
    if args.eid_file is not None:
        requested = set(pd.read_csv(args.eid_file, usecols=["eid"])["eid"].astype(str))
        rows = [(eid, path) for eid, path in rows if eid in requested]
    if args.limit > 0:
        rows = rows[:args.limit]
    rows = [(eid, path) for eid, path in rows if eid not in completed]
    runner = QwenRunner(QWEN_PATH) if args.model == "qwen" else PulseRunner(PULSE_PATH)
    print(f"model={runner.name} pending={len(rows)} completed={len(completed)} output={out_path}")

    with out_path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        if mode == "w":
            writer.writeheader()
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            outputs = runner.generate([path for _, path in batch], args.max_new_tokens)
            for (eid, path), raw in zip(batch, outputs):
                scores = parse_scores(raw)
                writer.writerow({
                    "eid": eid,
                    "image": str(path),
                    "model": runner.name,
                    "prompt_version": PROMPT_VERSION,
                    **{key: scores[key] for key in SCORE_COLUMNS},
                    "parse_ok": int(all(scores[key] is not None for key in SCORE_COLUMNS)),
                    "range_clipped": int(scores["_range_clipped"]),
                    "raw_output": raw.replace("\n", " ").strip(),
                })
            handle.flush()
            print(f"processed={min(start + len(batch), len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
