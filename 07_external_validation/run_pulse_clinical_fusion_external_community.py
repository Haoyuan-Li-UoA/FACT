#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Table 1 / Figure 3, external community columns of the "PULSE-7B
#                 (ECG-only, zero-shot)" row (56.4% T1 / 67.0% T2 in Table 1;
#                 Figure 3's "PULSE (ECG-only, ours)" bars).
# Produces      : ONLY the ECG-only zero-shot mode of this script's output
#                 appears in the published Table 1 / Figure 3. The 'clinical'
#                 and 'clinical_ecg' zero-shot modes this script also runs
#                 were exploratory comparisons and are NOT shown in the
#                 submitted paper's tables or figures.
# Checklist ref : 1.2 (scope caveat above keeps exploratory results separate
#                 from headline claims).
# =============================================================================
"""Run PULSE-7B zero-shot in 'clinical' (text-only) and 'clinical_ecg' (text+image)
modes on the same locked external community T1 cohort used for the ECG-only PULSE run, so
all three PULSE modality results are on identical people -- matching the
clinical-variable set and prompt style already used for the commercial LLMs
(run_commercial_llm_ihd.py), for a fair three-way comparison.

PULSE-7B is architecturally LLaVA-based: the <image> token must be present for
the vision branch to hook in. For 'clinical' (text-only) mode a neutral blank
placeholder image is fed instead of a real ECG, with an explicit instruction
to disregard it -- the same "use only the clinical variables" framing used for
the commercial LLMs, just satisfying PULSE's architectural image requirement.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ecg-af-prognosis-AAAI-2027/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_commercial_llm_ihd import prepare_external_community, FEATURES, clinical_text  # noqa: E402
from run_zero_shot_vlm_baseline import parse_scores, SCORE_COLUMNS, PULSE_PATH  # noqa: E402

EID_FILE = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/baseline_cache/community_t1_balanced_eids.csv"
OUT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/zero_shot_vlm"
BLANK_IMAGE_PATH = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/baseline_cache/blank_placeholder.png"


def build_prompt(modality: str, clinical_desc: str | None) -> str:
    modality_instruction = {
        "clinical": "Use only the clinical variables provided below; disregard the attached image entirely.",
        "clinical_ecg": "Use both the clinical variables provided below and the visible 12-lead ECG image.",
    }[modality]
    clinical_part = f" Clinical variables: {clinical_desc}." if clinical_desc else ""
    return (
        "Analyze this case for ischemic heart disease risk. "
        f"{modality_instruction}{clinical_part} "
        "Return three ordinal risk scores for ranking patients; they are not calibrated probabilities. "
        "Return exactly one JSON object, replace each INTEGER with an integer from 0 to 100, and give no "
        "explanation: "
        '{"t1_current_ihd": INTEGER, "t2_new_ihd_5y": INTEGER, "t3_death_5y_if_ihd": INTEGER}'
    )


class PulseCustomPromptRunner:
    """Same model loading as PulseRunner, but accepts a fresh prompt per call
    (needed because clinical text differs per person) instead of one fixed
    prompt for the whole batch."""

    name = "PULSE-7B"

    def __init__(self, model_path: Path):
        pulse_root = ROOT / "PULSE/LLaVA"
        sys.path.insert(0, str(pulse_root))
        from llava.conversation import conv_templates
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.mm_utils import process_images, tokenizer_image_token
        from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
        from transformers import AutoTokenizer, CLIPImageProcessor

        self.conv_templates = conv_templates
        self.default_image_token = DEFAULT_IMAGE_TOKEN
        self.process_images = process_images
        self.tokenizer_image_token = tokenizer_image_token
        self.image_token_index = IMAGE_TOKEN_INDEX
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True)
        self.model = LlavaLlamaForCausalLM.from_pretrained(
            model_path, local_files_only=True, low_cpu_mem_usage=False, torch_dtype=torch.float16,
        ).to("cuda:0").eval()
        vision_tower = self.model.get_vision_tower()
        if getattr(vision_tower, "image_processor", None) is None:
            vision_tower.image_processor = CLIPImageProcessor.from_pretrained(
                self.model.config.mm_vision_tower, local_files_only=True
            )
        self.image_processor = vision_tower.image_processor

    def generate_one(self, image_path: Path, prompt_text: str, max_new_tokens: int = 64) -> str:
        conv = self.conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], self.default_image_token + "\n" + prompt_text)
        conv.append_message(conv.roles[1], None)
        full_prompt = conv.get_prompt()

        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            size = rgb.size
            img_copy = rgb.copy()
        image_tensor = self.process_images([img_copy], self.image_processor, self.model.config)
        if isinstance(image_tensor, list):
            image_tensor = [x.to("cuda:0", dtype=torch.float16) for x in image_tensor]
        else:
            image_tensor = image_tensor.to("cuda:0", dtype=torch.float16)
        input_ids = self.tokenizer_image_token(
            full_prompt, self.tokenizer, self.image_token_index, return_tensors="pt"
        ).unsqueeze(0).to("cuda:0")
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids, images=image_tensor, image_sizes=[size],
                do_sample=False, max_new_tokens=max_new_tokens, use_cache=True,
            )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["T1_prevalent", "T2_incident_strict"], default="T1_prevalent")
    ap.add_argument("--eid-file", type=Path, default=EID_FILE)
    ap.add_argument("--out-tag", default="community_t1_balanced")
    ap.add_argument("--score-col", default="t1_current_ihd",
                     help="Which of the 3 JSON keys to use for the final AUROC (t1_current_ihd / t2_new_ihd_5y)")
    ap.add_argument("--modalities", nargs="+", choices=["clinical", "clinical_ecg"], default=["clinical", "clinical_ecg"])
    ap.add_argument("--print-every", type=int, default=20)
    args = ap.parse_args()

    if not BLANK_IMAGE_PATH.exists():
        BLANK_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (800, 600), color=(128, 128, 128)).save(BLANK_IMAGE_PATH)

    eid_list = pd.read_csv(args.eid_file)["eid"].astype(str).tolist()
    external_community = prepare_external_community()
    external_community = external_community[external_community["task"] == args.task].copy()
    external_community["source_id"] = external_community["source_id"].astype(str)
    cohort = external_community[external_community["source_id"].isin(eid_list)].copy()
    print(f"cohort n={len(cohort)} (expected {len(eid_list)})")

    runner = PulseCustomPromptRunner(PULSE_PATH)

    for modality in args.modalities:
        out_path = OUT_DIR / f"pulse_{args.out_tag}_{modality}_predictions.csv"
        rows_done = set()
        if out_path.exists():
            rows_done = set(pd.read_csv(out_path, usecols=["eid"])["eid"].astype(str))
        mode = "a" if rows_done else "w"
        with out_path.open(mode, newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["eid", "label", "modality", *SCORE_COLUMNS, "parse_ok", "raw_output"])
            if mode == "w":
                writer.writeheader()
            for i, (_, row) in enumerate(cohort.iterrows()):
                if row["source_id"] in rows_done:
                    continue
                desc = clinical_text(row) if modality in {"clinical", "clinical_ecg"} else None
                prompt_text = build_prompt(modality, desc)
                image_path = BLANK_IMAGE_PATH if modality == "clinical" else Path(row["image"])
                raw = runner.generate_one(image_path, prompt_text)
                scores = parse_scores(raw)
                writer.writerow({
                    "eid": row["source_id"], "label": int(row["label"]), "modality": modality,
                    **{k: scores[k] for k in SCORE_COLUMNS},
                    "parse_ok": int(all(scores[k] is not None for k in SCORE_COLUMNS)),
                    "raw_output": raw.replace("\n", " ").strip(),
                })
                handle.flush()
                if (i + 1) % args.print_every == 0:
                    print(f"[{modality}] processed={i + 1}/{len(cohort)}", flush=True)
        print(f"[{modality}] done -> {out_path}")

    for modality in args.modalities:
        out_path = OUT_DIR / f"pulse_{args.out_tag}_{modality}_predictions.csv"
        df = pd.read_csv(out_path)
        df = df[df.parse_ok == 1]
        y = df["label"].astype(int).to_numpy()
        s = df[args.score_col].to_numpy(float)
        auc = roc_auc_score(y, s)
        rng = np.random.default_rng(20260718)
        vals = []
        for _ in range(2000):
            idx = rng.integers(0, len(y), len(y))
            if len(np.unique(y[idx])) == 2:
                vals.append(roc_auc_score(y[idx], s[idx]))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        print(f"[{modality}] n={len(y)} positives={int(y.sum())} AUROC={auc:.3f} (95% CI {lo:.3f}-{hi:.3f})")


if __name__ == "__main__":
    main()
