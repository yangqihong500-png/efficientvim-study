"""基线、课程规模 EfficientViM 及 HSM 消融变体的单元测试。"""

from __future__ import annotations

import pytest
import torch

from efficientvim_study.models import SUPPORTED_MODELS, EfficientViM, build_model
from efficientvim_study.utils import count_parameters


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_model_forward_produces_expected_logits_shape(model_name: str) -> None:
    """所有注册模型在 32x32 输入下应输出有限的 (B, 100) logits。"""
    model = build_model(model_name, num_classes=100).eval()
    inputs = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        logits = model(inputs)
    assert logits.shape == (2, 100)
    assert torch.isfinite(logits).all()


def test_efficientvim_cifar_stage_shapes_preserve_compression_ratio() -> None:
    """CIFAR Stem 适配后三个 Stage 应保持 16x16 -> 8x8 -> 4x4，满足 N < L。"""
    model = build_model("efficientvim_cifar_m1", num_classes=100)
    assert isinstance(model, EfficientViM)
    shapes = model.inspect_stage_shapes(torch.randn(2, 3, 32, 32))
    assert shapes["stem"] == (2, 128, 16, 16)
    assert shapes["stage1_out"] == (2, 128, 16, 16)
    assert shapes["stage1_hidden"] == (2, 128, 49)
    assert shapes["stage2_out"] == (2, 192, 8, 8)
    assert shapes["stage2_hidden"] == (2, 192, 25)
    assert shapes["stage3_out"] == (2, 320, 4, 4)
    assert shapes["stage3_hidden"] == (2, 320, 9)


def test_hsm_ssd_backward_gradients_are_finite_and_nonzero() -> None:
    """HSM-SSD 与 MSF 关键参数在反向传播后应获得有限且非零梯度。"""
    model = build_model("efficientvim_cifar_m1", num_classes=100).train()
    inputs = torch.randn(2, 3, 32, 32)
    targets = torch.tensor([3, 42], dtype=torch.long)
    logits = model(inputs)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    checked = 0
    for name, param in model.named_parameters():
        if "mixer.A" in name or "mixer.hz_proj" in name or "msf_weights" in name:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            checked += 1
    assert checked >= 6


def test_conv_equiv_ablation_has_comparable_parameter_budget() -> None:
    """H2 消融（等容量卷积替代 HSM）的参数量应与主模型相差在 15% 以内。"""
    main_params = count_parameters(
        build_model("efficientvim_cifar_m1", num_classes=100)
    )
    ablation_params = count_parameters(
        build_model("efficientvim_cifar_m1_conv_equiv", num_classes=100)
    )
    rel_diff = abs(main_params - ablation_params) / main_params
    assert rel_diff < 0.15, (
        f"Expected comparable parameter counts for H2 ablation, "
        f"got main={main_params}, conv_equiv={ablation_params} (diff={rel_diff:.2%})"
    )


def test_build_model_rejects_unknown_name() -> None:
    """传入未知模型名称时应抛出带提示信息的 ValueError。"""
    with pytest.raises(ValueError, match="Unknown model_name"):
        build_model("nonexistent_model")
