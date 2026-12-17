"""官方 EfficientViM-M1 单批前向审计脚本（对应指导书「层级 A 运行复核」）。

用于验证官方仓库在当前 GPU 环境下的模型构建、参数量、FLOPs，以及
224x224（论文原设置）与 32x32（CIFAR-100 尺寸）在各 Stage 的特征图和隐藏状态尺寸。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="运行官方 EfficientViM-M1 单批前向并打印各 Stage 张量尺寸。"
    )
    parser.add_argument(
        "--official-repo",
        type=Path,
        default=Path("reference/EfficientViM"),
        help="官方 EfficientViM 仓库根目录路径（默认：reference/EfficientViM）。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="单批前向的批大小（默认：2）。",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[224, 32],
        help="待检查的输入图像边长列表（默认：224 32）。",
    )
    return parser.parse_args()


def main() -> None:
    """执行官方模型单批前向审计。"""
    args = parse_args()
    cls_dir = (args.official_repo / "classification").resolve()
    if not cls_dir.exists():
        raise FileNotFoundError(f"未找到官方仓库 classification 目录: {cls_dir}")

    # 仅在独立审计脚本中引入参考仓库路径；正式代码放在 src/ 并以可编辑包导入。
    sys.path.insert(0, str(cls_dir))
    from models.EfficientViM import EfficientViM_M1  # noqa: PLC0415

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name})")
    print(f"PyTorch: {torch.__version__}")

    model = EfficientViM_M1(num_classes=1000).to(device).eval()
    num_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"EfficientViM-M1 Params: {num_params_m:.2f} M")

    if device.type == "cuda":
        flops_m = model.flops((3, 224, 224)) / 1e6
        print(f"EfficientViM-M1 FLOPs (224x224): {flops_m:.1f} M")

    for size in args.sizes:
        dummy = torch.randn(args.batch_size, 3, size, size, device=device)
        print(f"\n=== Input shape: {tuple(dummy.shape)} ===")
        with torch.no_grad():
            x = model.patch_embed(dummy)
            num_tokens = x.shape[2] * x.shape[3]
            print(f"  After Stem (16x down): {tuple(x.shape)} (tokens L={num_tokens})")
            for idx, stage in enumerate(model.stages, start=1):
                x, x_out, hidden = stage(x)
                print(
                    f"  After Stage {idx}: "
                    f"stage_out={tuple(x_out.shape)}, "
                    f"next_in={tuple(x.shape)}, "
                    f"hidden_h={tuple(hidden.shape)} (N={hidden.shape[2]})"
                )
            logits = model(dummy)
            print(f"  Final logits: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
