"""命令行入口（支持 --help）。"""

from __future__ import annotations

import argparse
import logging

import torch

from efficientvim_study.models import SUPPORTED_MODELS, EfficientViM, build_model
from efficientvim_study.utils import count_parameters, get_device, setup_logging

logger = logging.getLogger(__name__)


def _cmd_inspect_models(args: argparse.Namespace) -> None:
    """构建全部模型，打印参数量、前向输出尺寸及 EfficientViM 各 Stage 形状。"""
    device = get_device(prefer_cuda=not args.cpu)
    logger.info("Running model inspection on device=%s", device)
    dummy = torch.randn(
        args.batch_size, 3, args.image_size, args.image_size, device=device
    )

    print(f"Device: {device} | Input: {tuple(dummy.shape)}")
    print(f"{'Model':<34} {'Params (M)':>10} {'Logits':>14}")
    print("-" * 62)

    for name in SUPPORTED_MODELS:
        model = build_model(name, num_classes=args.num_classes).to(device).eval()
        params_m = count_parameters(model) / 1e6
        with torch.no_grad():
            logits = model(dummy)
        print(f"{name:<34} {params_m:>10.2f} {str(tuple(logits.shape)):>14}")
        if (
            args.show_stages
            and isinstance(model, EfficientViM)
            and name == "efficientvim_cifar_m1"
        ):
            shapes = model.inspect_stage_shapes(dummy)
            print("  [Stage shapes for efficientvim_cifar_m1]")
            for key, shape in shapes.items():
                print(f"    {key:<16}: {shape}")


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="efficientvim-study",
        description="EfficientViM (CVPR 2025) 课程规模复现与效率分析 CLI。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect-models",
        help="检查全部基线、课程规模 EfficientViM 与消融模型的参数量和输出形状。",
    )
    inspect_parser.add_argument(
        "--batch-size", type=int, default=2, help="测试批大小。"
    )
    inspect_parser.add_argument(
        "--image-size", type=int, default=32, help="输入图像边长。"
    )
    inspect_parser.add_argument(
        "--num-classes", type=int, default=100, help="分类类别数。"
    )
    inspect_parser.add_argument(
        "--cpu", action="store_true", help="强制在 CPU 上检查。"
    )
    inspect_parser.add_argument(
        "--show-stages",
        action="store_true",
        help="额外打印 efficientvim_cifar_m1 的各 Stage 张量尺寸。",
    )
    inspect_parser.set_defaults(func=_cmd_inspect_models)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI 主入口。"""
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
