"""通用工具：随机性控制、日志初始化、设备选择与参数统计。"""

from __future__ import annotations

import logging
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """固定 Python、NumPy 与 PyTorch 随机种子。

    Args:
        seed: 随机种子整数。
        deterministic: 是否启用 PyTorch 确定性算法告警模式。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # 部分 CUDA 算子在不同驱动/硬件上仍可能存在微小浮点波动，报告中需说明。
        torch.use_deterministic_algorithms(True, warn_only=True)


def setup_logging(level: int = logging.INFO, log_file: Path | None = None) -> None:
    """配置标准日志输出格式。

    Args:
        level: 日志级别，默认 INFO。
        log_file: 可选日志文件路径；若提供则同时写入文件。
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def get_device(prefer_cuda: bool = True) -> torch.device:
    """返回优先使用的计算设备。

    Args:
        prefer_cuda: 若为 True 且 CUDA 可用则返回 cuda，否则返回 cpu。

    Returns:
        torch.device 实例。
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """统计模型参数量。

    Args:
        model: PyTorch 模型实例。
        trainable_only: 是否只统计需要梯度的参数。

    Returns:
        参数总数。
    """
    params = (p for p in model.parameters() if (not trainable_only or p.requires_grad))
    return sum(p.numel() for p in params)


def get_git_commit() -> str:
    """获取当前 Git 仓库的短 commit 哈希，不可用时返回 'unknown'。"""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"
