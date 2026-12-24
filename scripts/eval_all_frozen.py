"""方案冻结后一次性对全部已完成模型执行独立测试集无偏评估。

仅评估已在验证集上选定的 best_model.pt，输出逐样本预测、逐类准确率、
混淆矩阵与 eval_test_summary.json，绝不回流调参。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from efficientvim_study.config import load_config
from efficientvim_study.evaluate import evaluate_checkpoint
from efficientvim_study.utils import get_device, setup_logging

DEFAULT_EXPERIMENTS: tuple[tuple[str, str], ...] = (
    ("configs/resnet18_cifar100.yaml", "P1_Baseline_ResNet18"),
    ("configs/mobilenetv3_small_cifar100.yaml", "P1_Baseline_MobileNetV3Small"),
    ("configs/efficientvim_cifar_m1.yaml", "P1_EfficientViM_M1"),
    ("configs/ablation_conv_equiv.yaml", "P1_Ablation_ConvEquiv"),
    ("configs/efficientvim_cifar_mini.yaml", "P1_EfficientViM_Mini"),
    ("configs/kd_efficientvim_mini.yaml", "P1_KD_EfficientViM_Mini"),
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="对全部冻结的 3 种子模型一次性执行独立测试集评估。"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 1024, 2026],
        help="随机种子列表（默认：42 1024 2026）。",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/raw"),
        help="原始实验目录（默认：results/raw）。",
    )
    parser.add_argument("--cpu", action="store_true", help="强制在 CPU 上评估。")
    return parser.parse_args()


def main() -> None:
    """批量评估全部冻结权重。"""
    setup_logging()
    args = parse_args()
    device = get_device(prefer_cuda=not args.cpu)

    evaluated = 0
    for cfg_rel, exp_name in DEFAULT_EXPERIMENTS:
        cfg_path = Path(cfg_rel)
        if not cfg_path.exists():
            print(f"[SKIP] Missing config: {cfg_path}")
            continue
        for seed in args.seeds:
            run_dir = args.results_dir / f"{exp_name}_seed{seed}"
            ckpt = run_dir / "best_model.pt"
            if not ckpt.exists():
                print(f"[SKIP] Missing checkpoint: {ckpt}")
                continue
            cfg = load_config(cfg_path)
            cfg.train.seed = seed
            summary = evaluate_checkpoint(
                cfg=cfg,
                checkpoint_path=ckpt,
                split="test",
                device=device,
            )
            print(
                f"[OK] {exp_name}_seed{seed:<4} | "
                f"Test Top-1={summary['top1']:.2f}% | "
                f"Top-5={summary['top5']:.2f}% | "
                f"Loss={summary['loss']:.4f}"
            )
            evaluated += 1

    print(f"\nCompleted unbiased test evaluation for {evaluated} frozen checkpoints.")


if __name__ == "__main__":
    main()
