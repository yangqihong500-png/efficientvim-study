"""指标计算、知识蒸馏损失与误差分析工具。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray


def topk_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: tuple[int, ...] = (1, 5),
) -> dict[int, float]:
    """计算一个批次的 Top-k 准确率（百分比 0~100）。

    Args:
        logits: 预测 logits，形状 (B, C)。
        targets: 真实整数标签，形状 (B,)。
        topk: 需要计算的 k 值元组。

    Returns:
        形如 {1: top1_pct, 5: top5_pct} 的字典。
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits, got shape={tuple(logits.shape)}")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Batch size mismatch: logits={tuple(logits.shape)}, "
            f"targets={tuple(targets.shape)}"
        )
    batch_size = targets.shape[0]
    if batch_size == 0:
        raise ValueError("Cannot compute accuracy on empty batch.")

    max_k = min(max(topk), logits.shape[1])
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))

    results: dict[int, float] = {}
    for k in topk:
        eff_k = min(k, logits.shape[1])
        correct_k = correct[:eff_k].reshape(-1).float().sum().item()
        results[k] = 100.0 * correct_k / batch_size
    return results


def knowledge_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.5,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """计算知识蒸馏损失（指导书项目 1 公式）。

    L_KD = (1 - alpha) * L_CE(z_s, y)
           + alpha * T^2 * KL(softmax(z_t / T) || softmax(z_s / T))

    Args:
        student_logits: 学生模型 logits，形状 (B, C)。
        teacher_logits: 教师模型 logits，形状 (B, C)（内部自动 detach）。
        targets: 真实标签，形状 (B,)。
        temperature: 蒸馏温度 T > 0。
        alpha: 蒸馏损失权重 lambda ∈ [0, 1]。
        label_smoothing: 交叉熵标签平滑系数。

    Returns:
        标量损失张量。
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    ce_loss = F.cross_entropy(student_logits, targets, label_smoothing=label_smoothing)
    if alpha == 0.0:
        return ce_loss

    log_p_s = F.log_softmax(student_logits / temperature, dim=1)
    p_t = F.softmax(teacher_logits.detach() / temperature, dim=1)
    kl_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (
        temperature * temperature
    )
    return (1.0 - alpha) * ce_loss + alpha * kl_loss


def compute_confusion_matrix(
    preds: NDArray[np.int64],
    targets: NDArray[np.int64],
    num_classes: int,
) -> NDArray[np.int64]:
    """计算 (num_classes, num_classes) 混淆矩阵（行=真实，列=预测）。"""
    if preds.shape != targets.shape:
        raise ValueError(
            f"preds and targets must have the same length/shape, "
            f"got {preds.shape} vs {targets.shape}"
        )
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if preds.size > 0 and (
        preds.min() < 0
        or preds.max() >= num_classes
        or targets.min() < 0
        or targets.max() >= num_classes
    ):
        raise ValueError(f"Label out of range [0, {num_classes - 1}].")

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (targets, preds), 1)
    return cm


def compute_per_class_accuracy(
    cm: NDArray[np.int64],
    class_names: Sequence[str] | None = None,
) -> list[dict[str, float | int | str]]:
    """根据混淆矩阵计算逐类准确率及最常见错分类别。"""
    num_classes = cm.shape[0]
    names = (
        list(class_names)
        if class_names is not None
        else [f"class_{i}" for i in range(num_classes)]
    )
    rows: list[dict[str, float | int | str]] = []
    for idx in range(num_classes):
        total = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        acc = (100.0 * correct / total) if total > 0 else 0.0
        off_diag = cm[idx].copy()
        off_diag[idx] = -1
        top_err_idx = int(np.argmax(off_diag))
        top_err_count = int(max(0, off_diag[top_err_idx]))
        rows.append(
            {
                "class_id": idx,
                "class_name": names[idx],
                "total": total,
                "correct": correct,
                "accuracy": round(acc, 4),
                "most_confused_with": names[top_err_idx] if top_err_count > 0 else "",
                "most_confused_count": top_err_count,
            }
        )
    return rows
