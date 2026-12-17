"""命令行统一入口：支持 inspect-models / train / evaluate / benchmark。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from efficientvim_study.benchmark import run_benchmark_suite
from efficientvim_study.config import load_config
from efficientvim_study.evaluate import evaluate_checkpoint
from efficientvim_study.models import SUPPORTED_MODELS, EfficientViM, build_model
from efficientvim_study.train import train_experiment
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


def _cmd_train(args: argparse.Namespace) -> None:
    """按 YAML 配置执行训练（支持命令行覆写随机种子或轮数）。"""
    cfg = load_config(Path(args.config))
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.no_resume:
        cfg.train.resume = False
    device = get_device(prefer_cuda=not args.cpu)
    summary = train_experiment(cfg, device=device)
    print(
        f"Done: {summary['experiment_name']} (seed={summary['seed']}) | "
        f"best_val_top1={summary['best_val_top1']:.2f}% @ ep {summary['best_epoch']} | "
        f"time={summary['total_train_time_sec']:.1f}s | "
        f"peak_mem={summary['peak_gpu_mem_mb']:.1f} MB"
    )


def _cmd_evaluate(args: argparse.Namespace) -> None:
    """加载最佳权重并在 val/test 集上执行无偏评估与误差分析导出。"""
    cfg = load_config(Path(args.config))
    if args.seed is not None:
        cfg.train.seed = args.seed
    device = get_device(prefer_cuda=not args.cpu)
    summary = evaluate_checkpoint(
        cfg=cfg,
        checkpoint_path=Path(args.checkpoint),
        split=args.split,
        device=device,
    )
    print(
        f"Eval [{summary['split']}] {summary['model_name']} | "
        f"top1={summary['top1']:.2f}% | top5={summary['top5']:.2f}% | "
        f"loss={summary['loss']:.4f}"
    )


def _cmd_benchmark(args: argparse.Namespace) -> None:
    """运行多模型、多分辨率、多批大小的推理延迟与吞吐基准测试。"""
    device = get_device(prefer_cuda=not args.cpu)
    models = tuple(args.models) if args.models else SUPPORTED_MODELS
    rows = run_benchmark_suite(
        model_names=models,
        image_sizes=tuple(args.image_sizes),
        batch_sizes=tuple(args.batch_sizes),
        precision=args.precision,
        warmup_iters=args.warmup,
        measure_iters=args.iters,
        output_dir=Path(args.output_dir),
        device=device,
    )
    print(f"Benchmark completed ({len(rows)} settings) -> {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="efficientvim-study",
        description="EfficientViM (CVPR 2025) 课程规模复现与效率分析 CLI。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. inspect-models
    inspect_p = subparsers.add_parser(
        "inspect-models",
        help="检查全部基线、课程规模 EfficientViM 与消融模型的参数量和输出形状。",
    )
    inspect_p.add_argument("--batch-size", type=int, default=2, help="测试批大小。")
    inspect_p.add_argument("--image-size", type=int, default=32, help="输入图像边长。")
    inspect_p.add_argument("--num-classes", type=int, default=100, help="分类类别数。")
    inspect_p.add_argument("--cpu", action="store_true", help="强制在 CPU 上检查。")
    inspect_p.add_argument(
        "--show-stages",
        action="store_true",
        help="额外打印 efficientvim_cifar_m1 的各 Stage 张量尺寸。",
    )
    inspect_p.set_defaults(func=_cmd_inspect_models)

    # 2. train
    train_p = subparsers.add_parser("train", help="按 YAML 配置文件训练模型。")
    train_p.add_argument(
        "--config", type=str, required=True, help="YAML 配置文件路径。"
    )
    train_p.add_argument("--seed", type=int, default=None, help="覆写随机种子。")
    train_p.add_argument("--epochs", type=int, default=None, help="覆写训练轮数。")
    train_p.add_argument("--no-resume", action="store_true", help="忽略断点重新训练。")
    train_p.add_argument("--cpu", action="store_true", help="强制使用 CPU。")
    train_p.set_defaults(func=_cmd_train)

    # 3. evaluate
    eval_p = subparsers.add_parser(
        "evaluate", help="在验证集或测试集上评估已冻结模型并导出误差分析。"
    )
    eval_p.add_argument("--config", type=str, required=True, help="YAML 配置路径。")
    eval_p.add_argument(
        "--checkpoint", type=str, required=True, help="模型权重路径（best_model.pt）。"
    )
    eval_p.add_argument(
        "--split",
        type=str,
        default="test",
        choices=("val", "test"),
        help="评估数据集划分（默认 test）。",
    )
    eval_p.add_argument("--seed", type=int, default=None, help="记录对应的随机种子。")
    eval_p.add_argument("--cpu", action="store_true", help="强制使用 CPU。")
    eval_p.set_defaults(func=_cmd_evaluate)

    # 4. benchmark
    bench_p = subparsers.add_parser(
        "benchmark", help="预热并同步测量参数量、FLOPs、显存、延迟与吞吐。"
    )
    bench_p.add_argument(
        "--models", nargs="+", default=None, help="待测模型列表，默认全部模型。"
    )
    bench_p.add_argument(
        "--image-sizes",
        type=int,
        nargs="+",
        default=[32],
        help="测试输入分辨率列表（如 32 64 224）。",
    )
    bench_p.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 16, 64, 128],
        help="测试批大小列表（默认 1 16 64 128）。",
    )
    bench_p.add_argument(
        "--precision",
        type=str,
        default="fp32",
        choices=("fp32", "fp16"),
        help="推理精度格式。",
    )
    bench_p.add_argument("--warmup", type=int, default=50, help="预热迭代次数。")
    bench_p.add_argument("--iters", type=int, default=100, help="正式计时迭代次数。")
    bench_p.add_argument(
        "--output-dir",
        type=str,
        default="results/benchmarks",
        help="基准结果输出目录。",
    )
    bench_p.add_argument("--cpu", action="store_true", help="强制使用 CPU。")
    bench_p.set_defaults(func=_cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI 主入口。"""
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
