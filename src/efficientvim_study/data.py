"""CIFAR-100 数据加载、固定分层划分与防泄漏检查。

防泄漏设计：
1. 官方 50,000 张训练集按固定随机种子分层切分为 90% 训练 + 10% 验证，并保存索引。
2. 所有模型与消融实验强制复用同一划分 JSON，并校验 train/val 索引完全互斥。
3. 官方 10,000 张测试集仅在方案冻结后由 evaluate 模块调用，绝不参与训练或早停。
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from efficientvim_study.config import ExperimentConfig

logger = logging.getLogger(__name__)

# CIFAR-100 标准通道均值与标准差（仅基于训练集统计）
CIFAR100_MEAN: tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
CIFAR100_STD: tuple[float, float, float] = (0.2675, 0.2565, 0.2761)


def create_stratified_split(
    targets: Sequence[int],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """按类别分层切分训练集与验证集索引。

    Args:
        targets: 长度为 N 的整数类别标签序列。
        val_ratio: 验证集比例，范围 (0, 0.5)。
        seed: 控制划分顺序的固定随机种子。

    Returns:
        (train_indices, val_indices)，两者互斥且合并后覆盖全部样本。
    """
    if not 0.0 < val_ratio < 0.5:
        raise ValueError(f"val_ratio must be in (0, 0.5), got {val_ratio}.")
    if len(targets) == 0:
        raise ValueError("targets must not be empty.")

    class_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        class_to_indices[int(label)].append(idx)

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for label in sorted(class_to_indices.keys()):
        indices = np.array(class_to_indices[label], dtype=np.int64)
        rng.shuffle(indices)
        n_val = max(1, int(round(len(indices) * val_ratio)))
        if n_val >= len(indices):
            raise ValueError(
                f"Class {label} has too few samples ({len(indices)}) "
                f"for val_ratio={val_ratio}."
            )
        val_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())

    train_indices.sort()
    val_indices.sort()
    return train_indices, val_indices


def validate_disjoint_split(
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    total_size: int,
) -> None:
    """校验 train/val 索引互斥、无重复且覆盖完整数据集。"""
    train_set = set(train_indices)
    val_set = set(val_indices)
    if len(train_set) != len(train_indices) or len(val_set) != len(val_indices):
        raise ValueError("Duplicate indices detected in train/val split.")
    overlap = train_set & val_set
    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} overlapping indices "
            "between train and val splits."
        )
    if len(train_set) + len(val_set) != total_size:
        raise ValueError(
            f"Split size mismatch: {len(train_set)} + {len(val_set)} != {total_size}."
        )


def load_or_create_split(
    targets: Sequence[int],
    split_path: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """读取已锁定的划分文件；若不存在则生成并持久化保存。"""
    if split_path.exists():
        payload = json.loads(split_path.read_text(encoding="utf-8"))
        train_indices = [int(i) for i in payload["train_indices"]]
        val_indices = [int(i) for i in payload["val_indices"]]
        validate_disjoint_split(train_indices, val_indices, len(targets))
        logger.info(
            "Loaded locked split from %s (train=%d, val=%d)",
            split_path,
            len(train_indices),
            len(val_indices),
        )
        return train_indices, val_indices

    train_indices, val_indices = create_stratified_split(
        targets, val_ratio=val_ratio, seed=seed
    )
    validate_disjoint_split(train_indices, val_indices, len(targets))
    split_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "cifar100",
        "val_ratio": val_ratio,
        "split_seed": seed,
        "num_train": len(train_indices),
        "num_val": len(val_indices),
        "train_indices": train_indices,
        "val_indices": val_indices,
    }
    split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(
        "Created and locked new split at %s (train=%d, val=%d)",
        split_path,
        len(train_indices),
        len(val_indices),
    )
    return train_indices, val_indices


def build_cifar100_transforms(is_train: bool) -> transforms.Compose:
    """构建统一 CIFAR-100 预处理与数据增强流水线（全部模型完全一致）。"""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def build_cifar100_loaders(
    cfg: ExperimentConfig,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """构建 CIFAR-100 的 train / val / test DataLoader 与类别名称列表。"""
    data_root = Path(cfg.data.data_dir)
    data_root.mkdir(parents=True, exist_ok=True)

    train_full = datasets.CIFAR100(
        root=str(data_root),
        train=True,
        download=True,
        transform=build_cifar100_transforms(is_train=True),
    )
    val_full = datasets.CIFAR100(
        root=str(data_root),
        train=True,
        download=False,
        transform=build_cifar100_transforms(is_train=False),
    )
    test_ds = datasets.CIFAR100(
        root=str(data_root),
        train=False,
        download=True,
        transform=build_cifar100_transforms(is_train=False),
    )

    train_indices, val_indices = load_or_create_split(
        targets=train_full.targets,
        split_path=Path(cfg.data.split_file),
        val_ratio=cfg.data.val_ratio,
        seed=cfg.data.split_seed,
    )

    train_ds = Subset(train_full, train_indices)
    val_ds = Subset(val_full, val_indices)

    generator = torch.Generator()
    generator.manual_seed(cfg.train.seed)

    pin_memory = cfg.data.pin_memory and torch.cuda.is_available()
    persistent = cfg.data.num_workers > 0
    common_kwargs = {
        "batch_size": cfg.train.batch_size,
        "num_workers": cfg.data.num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent,
    }

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        drop_last=False,
        generator=generator,
        worker_init_fn=_worker_init_fn,
        **common_kwargs,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **common_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **common_kwargs)
    return train_loader, val_loader, test_loader, list(train_full.classes)
