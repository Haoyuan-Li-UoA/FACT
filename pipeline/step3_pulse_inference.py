"""
Step 3: 用 PULSE-7B 对 ukb_ecg_row 下的 ECG 图片批量推理
输入 ECG 图片需先由 ecg-image-kit 从 XML 生成
输出: data/pulse_inference_results.jsonl
"""
import sys
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PULSE" / "LLaVA"))

import torch
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
from PIL import Image

MODEL_PATH = "PULSE-ECG/PULSE-7B"
OUT_DIR    = ROOT / "data"
DEFAULT_QUERY = "What are the main features in this ECG image?"


def load_model():
    disable_torch_init()
    name = get_model_name_from_path(MODEL_PATH)
    return load_pretrained_model(MODEL_PATH, None, name)


def infer_single(image_path, query, tokenizer, model, image_processor,
                 temperature=0.2, max_new_tokens=512):
    image = Image.open(image_path).convert("RGB")
    images_tensor = process_images([image], image_processor, model.config).to(
        model.device, dtype=torch.float16
    )
    qs = DEFAULT_IMAGE_TOKEN + "\n" + query
    conv = conv_templates["llava_v1"].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    input_ids = (
        tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        .unsqueeze(0).cuda()
    )
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids, images=images_tensor, image_sizes=[image.size],
            do_sample=(temperature > 0), temperature=temperature,
            num_beams=1, max_new_tokens=max_new_tokens, use_cache=True,
        )
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def run(image_dir, query=DEFAULT_QUERY, glob_pattern="*.png"):
    OUT_DIR.mkdir(exist_ok=True)
    image_dir = Path(image_dir)
    images = sorted(image_dir.glob(glob_pattern))
    if not images:
        print(f"[Step 3] {image_dir} 下未找到图片"); return

    print(f"[Step 3] 加载模型...")
    tokenizer, model, image_processor, _ = load_model()
    print(f"[Step 3] 模型加载完成，开始推理 {len(images)} 张图片")

    out_path = OUT_DIR / "pulse_inference_results.jsonl"
    with open(out_path, "w") as f:
        for img in images:
            result = infer_single(img, query, tokenizer, model, image_processor)
            record = {"image": img.name, "query": query, "response": result}
            f.write(json.dumps(record) + "\n")
            print(f"  {img.name}: {result[:80]}...")

    print(f"[Step 3] 完成，结果写入 {out_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True, help="ECG图片目录")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--glob", default="*.png")
    args = parser.parse_args()
    run(args.image_dir, args.query, args.glob)
