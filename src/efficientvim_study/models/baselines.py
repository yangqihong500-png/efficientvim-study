"""CIFAR-100 公平基线模型与统一模型构建工厂。

说明：
- ResNet-18 与 MobileNetV3-Small 均针对 32x32 输入进行标准 CIFAR 步长适配，
  避免 ImageNet 专用 4x/32x 下采样在 32x32 图像上过早压缩空间分辨率。
- 所有适配细节均透明记录于配置与报告对照表中，确保与 EfficientViM-CIFAR 公平对比。
"""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import mobilenet_v3_small, resnet18

from efficientvim_study.models.efficientvim import EfficientViM

SUPPORTED_MODELS: tuple[str, ...] = (
    "resnet18_cifar",
    "mobilenet_v3_small_cifar",
    "efficientvim_cifar_m1",
    "efficientvim_cifar_mini",
    "efficientvim_cifar_m1_no_hsm",
    "efficientvim_cifar_m1_conv_equiv",
    "efficientvim_cifar_m1_no_msf",
)


def build_resnet18_cifar(num_classes: int = 100) -> nn.Module:
    """构建标准 CIFAR 适配版 ResNet-18（3x3 stride=1 Stem，无初始 MaxPool）。"""
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_mobilenet_v3_small_cifar(num_classes: int = 100) -> nn.Module:
    """构建 CIFAR 适配版 MobileNetV3-Small（调整首两次下采样步长保留空间分辨率）。"""
    model = mobilenet_v3_small(weights=None)
    # 原版 features[0][0] 与 features[1].block[0][0] 均为 stride=2；
    # 针对 32x32 输入将其改为 stride=1，使末层特征图保持 4x4 而非 1x1。
    first_conv = model.features[0][0]
    if isinstance(first_conv, nn.Conv2d):
        first_conv.stride = (1, 1)
    first_bneck_dw = model.features[1].block[0][0]
    if isinstance(first_bneck_dw, nn.Conv2d):
        first_bneck_dw.stride = (1, 1)
    last_linear = model.classifier[-1]
    if not isinstance(last_linear, nn.Linear):
        raise TypeError("Unexpected MobileNetV3-Small classifier structure.")
    model.classifier[-1] = nn.Linear(last_linear.in_features, num_classes)
    return model


def build_model(model_name: str, num_classes: int = 100) -> nn.Module:
    """按名称构建基线、课程规模 EfficientViM 或消融变体模型。

    Args:
        model_name: 模型名称，必须在 SUPPORTED_MODELS 中。
        num_classes: 分类类别数，CIFAR-100 默认为 100。

    Returns:
        初始化完成的 nn.Module 实例。

    Raises:
        ValueError: 当 model_name 不受支持时抛出。
    """
    if model_name == "resnet18_cifar":
        return build_resnet18_cifar(num_classes=num_classes)
    if model_name == "mobilenet_v3_small_cifar":
        return build_mobilenet_v3_small_cifar(num_classes=num_classes)
    if model_name == "efficientvim_cifar_m1":
        return EfficientViM(
            num_classes=num_classes,
            embed_dim=(128, 192, 320),
            depths=(2, 2, 2),
            state_dim=(49, 25, 9),
            stem_type="cifar",
            mixer_type="hsm_ssd",
            use_msf=True,
        )
    if model_name == "efficientvim_cifar_mini":
        return EfficientViM(
            num_classes=num_classes,
            embed_dim=(64, 128, 192),
            depths=(2, 2, 2),
            state_dim=(32, 16, 8),
            stem_type="cifar",
            mixer_type="hsm_ssd",
            use_msf=True,
        )
    if model_name == "efficientvim_cifar_m1_no_hsm":
        return EfficientViM(
            num_classes=num_classes,
            embed_dim=(128, 192, 320),
            depths=(2, 2, 2),
            state_dim=(49, 25, 9),
            stem_type="cifar",
            mixer_type="none",
            use_msf=True,
        )
    if model_name == "efficientvim_cifar_m1_conv_equiv":
        return EfficientViM(
            num_classes=num_classes,
            embed_dim=(128, 192, 320),
            depths=(2, 2, 2),
            state_dim=(49, 25, 9),
            stem_type="cifar",
            mixer_type="conv_equiv",
            use_msf=True,
        )
    if model_name == "efficientvim_cifar_m1_no_msf":
        return EfficientViM(
            num_classes=num_classes,
            embed_dim=(128, 192, 320),
            depths=(2, 2, 2),
            state_dim=(49, 25, 9),
            stem_type="cifar",
            mixer_type="hsm_ssd",
            use_msf=False,
        )
    raise ValueError(
        f"Unknown model_name={model_name!r}. Supported: {SUPPORTED_MODELS}"
    )
