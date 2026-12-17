"""配置加载、分层防泄漏划分、指标计算与蒸馏损失的单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from efficientvim_study.config import ExperimentConfig, load_config, save_config
from efficientvim_study.data import (
    create_stratified_split,
    load_or_create_split,
    validate_disjoint_split,
)
from efficientvim_study.metrics import (
    compute_confusion_matrix,
    compute_per_class_accuracy,
    knowledge_distillation_loss,
    topk_accuracy,
)


def test_config_roundtrip_and_validation(tmp_path: Path) -> None:
    """配置保存后再加载应保持一致，非法参数应抛出 ValueError。"""
    cfg = ExperimentConfig()
    cfg.model.name = "efficientvim_cifar_m1"
    cfg.train.epochs = 10
    cfg_path = tmp_path / "exp.yaml"
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded.model.name == "efficientvim_cifar_m1"
    assert loaded.train.epochs == 10

    loaded.data.val_ratio = 0.8
    with pytest.raises(ValueError, match="val_ratio"):
        loaded.validate()


def test_all_repo_configs_are_valid() -> None:
    """configs/ 目录下所有版本化实验配置文件都必须通过加载和校验。"""
    config_dir = Path("configs")
    yaml_files = sorted(config_dir.glob("*.yaml"))
    assert len(yaml_files) >= 5
    for yaml_path in yaml_files:
        cfg = load_config(yaml_path)
        assert cfg.model.num_classes == 100


def test_stratified_split_is_disjoint_balanced_and_repeatable(tmp_path: Path) -> None:
    """分层划分应互斥、每类比例精确、跨次加载一致，并拒绝数据泄漏。"""
    # 10 个类别，每类 20 个样本，共 200 样本；val_ratio=0.1 -> 每类 2 个验证样本
    targets = [cls_id for cls_id in range(10) for _ in range(20)]
    train_idx, val_idx = create_stratified_split(targets, val_ratio=0.1, seed=42)
    validate_disjoint_split(train_idx, val_idx, total_size=len(targets))

    assert len(train_idx) == 180
    assert len(val_idx) == 20
    val_labels = [targets[i] for i in val_idx]
    for cls_id in range(10):
        assert val_labels.count(cls_id) == 2

    # 持久化后重新加载必须完全一致
    split_file = tmp_path / "split.json"
    t1, v1 = load_or_create_split(targets, split_file, val_ratio=0.1, seed=42)
    t2, v2 = load_or_create_split(targets, split_file, val_ratio=0.1, seed=999)
    assert (t1, v1) == (t2, v2)

    # 重叠索引必须触发防泄漏报错
    with pytest.raises(ValueError, match="Data leakage"):
        validate_disjoint_split([0, 1, 2], [2, 3], total_size=4)


def test_topk_accuracy_and_confusion_matrix() -> None:
    """验证 Top-1/Top-5 准确率与混淆矩阵/逐类准确率的精确计算。"""
    logits = torch.tensor(
        [
            [5.0, 1.0, 0.0],
            [0.1, 3.0, 2.0],
            [2.5, 0.5, 1.0],
        ]
    )
    targets = torch.tensor([0, 2, 0])
    accs = topk_accuracy(logits, targets, topk=(1, 2))
    assert accs[1] == pytest.approx(200.0 / 3.0)
    assert accs[2] == pytest.approx(100.0)

    preds = np.array([0, 1, 0], dtype=np.int64)
    t_arr = np.array([0, 2, 0], dtype=np.int64)
    cm = compute_confusion_matrix(preds, t_arr, num_classes=3)
    assert cm[0, 0] == 2
    assert cm[2, 1] == 1

    per_class = compute_per_class_accuracy(cm, class_names=["cat", "dog", "bird"])
    assert per_class[0]["accuracy"] == pytest.approx(100.0)
    assert per_class[2]["most_confused_with"] == "dog"
    assert per_class[2]["most_confused_count"] == 1


def test_kd_loss_reduces_to_ce_when_alpha_zero_and_penalizes_divergence() -> None:
    """验证知识蒸馏公式边界：alpha=0 退化为 CE；师生一致时 KL 项为 0。"""
    student = torch.tensor([[2.0, 0.5, -1.0], [-0.5, 1.5, 0.2]], requires_grad=True)
    teacher = torch.tensor([[1.0, 2.5, -0.5], [0.2, 1.0, 0.5]])
    targets = torch.tensor([0, 1])

    loss_ce_only = knowledge_distillation_loss(
        student, teacher, targets, temperature=4.0, alpha=0.0
    )
    expected_ce = F.cross_entropy(student, targets)
    assert loss_ce_only.item() == pytest.approx(expected_ce.item(), rel=1e-5)

    loss_same = knowledge_distillation_loss(
        student, student.detach(), targets, temperature=4.0, alpha=0.5
    )
    assert loss_same.item() == pytest.approx(0.5 * expected_ce.item(), rel=1e-5)

    loss_kd = knowledge_distillation_loss(
        student, teacher, targets, temperature=4.0, alpha=0.5
    )
    assert loss_kd.item() > loss_same.item()
    loss_kd.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
