"""按指定 YAML 配置依次运行多个随机种子的训练脚本。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="按指定 YAML 配置依次运行多个随机种子的训练任务。"
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="YAML 配置文件路径。"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 1024, 2026],
        help="随机种子列表（默认：42 1024 2026）。",
    )
    parser.add_argument("--epochs", type=int, default=None, help="可选覆写训练轮数。")
    return parser.parse_args()


def main() -> None:
    """依次调用 CLI 执行多种子训练。"""
    args = parse_args()
    if not args.config.exists():
        raise FileNotFoundError(f"Config not found: {args.config}")

    for seed in args.seeds:
        cmd = [
            sys.executable,
            "-m",
            "efficientvim_study.cli",
            "train",
            "--config",
            str(args.config),
            "--seed",
            str(seed),
        ]
        if args.epochs is not None:
            cmd.extend(["--epochs", str(args.epochs)])
        print(f"\n>>> Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
