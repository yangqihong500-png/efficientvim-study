"""通用工具模块单元测试。"""

from __future__ import annotations

import torch

from efficientvim_study.utils import count_parameters, seed_everything


def test_seed_everything_produces_repeatable_tensors() -> None:
    """相同随机种子应产生完全一致的初始随机数序列。"""
    seed_everything(42, deterministic=False)
    first = torch.randn(4, 4)
    seed_everything(42, deterministic=False)
    second = torch.randn(4, 4)
    assert torch.equal(first, second)


def test_count_parameters_matches_linear_layer() -> None:
    """count_parameters 应精确统计权重与偏置数量。"""
    layer = torch.nn.Linear(10, 5, bias=True)
    assert count_parameters(layer) == 55
    layer.bias.requires_grad = False
    assert count_parameters(layer, trainable_only=True) == 50
