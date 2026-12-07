"""
主入口：按需运行各步骤
用法：
  python pipeline/run_pipeline.py --steps 1 2        # 运行 step1 + step2
  python pipeline/run_pipeline.py --steps 2c         # 补充临床指标
  python pipeline/run_pipeline.py --steps 2d 2e 2f   # 生成/修订 ukb_all 全量特征
  python pipeline/run_pipeline.py --steps all        # 运行全部
  python pipeline/run_pipeline.py --steps 3 --image-dir data/ecg_images
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))


def main():
    parser = argparse.ArgumentParser(description="ECG-Clinical Pipeline")
    parser.add_argument("--steps", nargs="+", default=["all"],
                        help="要运行的步骤: 1 2 2c 2d 2e 2f 3 或 all")
    parser.add_argument("--image-dir", default=None,
                        help="[Step 3] ECG图片目录")
    parser.add_argument("--query", default=None,
                        help="[Step 3] PULSE推理问题")
    args = parser.parse_args()

    steps = set(args.steps)
    run_all = "all" in steps

    if run_all or "1" in steps:
        print("=" * 50)
        print("Step 1: 重命名ECG XML文件")
        print("=" * 50)
        from step1_rename_ecg import run as run1
        run1()

    if run_all or "2" in steps:
        print("=" * 50)
        print("Step 2: 整合临床数据")
        print("=" * 50)
        from step2_clinical_preprocess import run as run2
        run2()

    if run_all or "2c" in steps:
        print("=" * 50)
        print("Step 2c: 补充临床指标")
        print("=" * 50)
        from step2c_add_supplemental_clinical_indicators import run as run2c
        run2c()

    if run_all or "2d" in steps:
        print("=" * 50)
        print("Step 2d: 构建 ukb_all 全 UKB 临床特征表")
        print("=" * 50)
        from step2d_build_ukb_all_features import run as run2d
        run2d()

    if run_all or "2e" in steps:
        print("=" * 50)
        print("Step 2e: 补充疾病日期和社会特征")
        print("=" * 50)
        from step2e_supplement_missing_features import run as run2e
        run2e()

    if run_all or "2f" in steps:
        print("=" * 50)
        print("Step 2f: 按 PDF 定义固化 SDH 特征")
        print("=" * 50)
        from step2f_sdh_and_indicator_finalize import run as run2f
        run2f()

    if run_all or "3" in steps:
        print("=" * 50)
        print("Step 3: PULSE-7B 推理")
        print("=" * 50)
        if not args.image_dir:
            print("[Step 3] 需要指定 --image-dir，跳过")
        else:
            from step3_pulse_inference import run as run3
            run3(args.image_dir, args.query or "What are the main features in this ECG image?")


if __name__ == "__main__":
    main()
