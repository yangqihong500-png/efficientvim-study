"""无偏测试集评估与误差分析导出模块（保存逐样本预测、逐类准确率与混淆矩阵）。"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from efficientvim_study.config import ExperimentConfig
from efficientvim_study.data import build_cifar100_loaders
from efficientvim_study.metrics import (
    compute_confusion_matrix,
    compute_per_class_accuracy,
    topk_accuracy,
)
from efficientvim_study.models import build_model
from efficientvim_study.utils import count_parameters, get_device, get_git_commit

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate_checkpoint(
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    split: str = "test",
    loader: DataLoader | None = None,
    class_names: Sequence[str] | None = None,
    device: torch.device | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """加载已冻结的最佳权重，在指定数据划分上评估并保存误差分析产物。

    Args:
        cfg: 实验配置。
        checkpoint_path: 权重文件路径（如 best_model.pt）。
        split: 评估划分，可选 'val' 或 'test'。
        loader: 可选自定义 DataLoader（用于测试）。
        class_names: 可选类别名列表。
        device: 可选计算设备。
        output_dir: 评估产物输出目录；默认保存到权重所在目录。

    Returns:
        包含 Top-1、Top-5、Loss 与最难/最易类别的评估摘要字典。
    """
    if split not in {"val", "test"}:
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    target_device = device if device is not None else get_device(prefer_cuda=True)

    if loader is None:
        _, val_loader, test_loader, cifar_classes = build_cifar100_loaders(cfg)
        loader = test_loader if split == "test" else val_loader
        if class_names is None:
            class_names = cifar_classes

    model = build_model(cfg.model.name, num_classes=cfg.model.num_classes).to(
        target_device
    )
    ckpt = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    state_dict = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_confs: list[np.ndarray] = []
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(target_device, non_blocking=True)
        targets = targets.to(target_device, non_blocking=True)
        logits = model(images)
        loss = F.cross_entropy(logits, targets)
        probs = F.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)
        accs = topk_accuracy(logits, targets, topk=(1, 5))

        bs = targets.shape[0]
        total_loss += loss.item() * bs
        total_top1 += accs[1] * bs
        total_top5 += accs[5] * bs
        total_samples += bs

        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        all_confs.append(confs.cpu().numpy())

    preds_arr = np.concatenate(all_preds).astype(np.int64)
    targets_arr = np.concatenate(all_targets).astype(np.int64)
    confs_arr = np.concatenate(all_confs).astype(np.float32)

    cm = compute_confusion_matrix(
        preds_arr, targets_arr, num_classes=cfg.model.num_classes
    )
    per_class = compute_per_class_accuracy(cm, class_names=class_names)
    sorted_classes = sorted(per_class, key=lambda r: float(r["accuracy"]))

    save_dir = output_dir if output_dir is not None else checkpoint_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. 保存逐样本预测（便于后续错误审查与置信度分析）
    pred_csv = save_dir / f"eval_{split}_predictions.csv"
    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sample_idx", "true_label", "pred_label", "confidence", "is_correct"]
        )
        for idx in range(len(targets_arr)):
            t_lbl = int(targets_arr[idx])
            p_lbl = int(preds_arr[idx])
            writer.writerow(
                [
                    idx,
                    t_lbl,
                    p_lbl,
                    round(float(confs_arr[idx]), 6),
                    int(t_lbl == p_lbl),
                ]
            )

    # 2. 保存逐类准确率与混淆矩阵
    per_class_csv = save_dir / f"eval_{split}_per_class.csv"
    with per_class_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class[0].keys()))
        writer.writeheader()
        writer.writerows(per_class)
    np.save(save_dir / f"eval_{split}_confusion_matrix.npy", cm)

    denom = max(1, total_samples)
    summary = {
        "experiment_name": cfg.output.experiment_name,
        "model_name": cfg.model.name,
        "seed": cfg.train.seed,
        "split": split,
        "git_commit": get_git_commit(),
        "checkpoint": str(checkpoint_path),
        "params_m": round(count_parameters(model) / 1e6, 4),
        "num_samples": total_samples,
        "loss": round(total_loss / denom, 5),
        "top1": round(total_top1 / denom, 4),
        "top5": round(total_top5 / denom, 4),
        "worst_5_classes": sorted_classes[:5],
        "best_5_classes": list(reversed(sorted_classes[-5:])),
    }
    summary_path = save_dir / f"eval_{split}_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Evaluated %s [%s] | top1=%.2f%% top5=%.2f%% loss=%.4f -> %s",
        cfg.model.name,
        split,
        summary["top1"],
        summary["top5"],
        summary["loss"],
        summary_path,
    )
    return summary
