"""实验配置的数据结构定义、YAML 读写与运行时校验（单一事实来源）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from efficientvim_study.models import SUPPORTED_MODELS


@dataclass
class DataConfig:
    """数据集与划分配置。"""

    dataset: str = "cifar100"
    data_dir: str = "data/raw"
    split_file: str = "data/splits/cifar100_val10_seed42.json"
    val_ratio: float = 0.1
    split_seed: int = 42
    num_workers: int = 2
    pin_memory: bool = True


@dataclass
class ModelConfig:
    """模型配置。"""

    name: str = "resnet18_cifar"
    num_classes: int = 100


@dataclass
class TrainConfig:
    """统一训练超参数配置（所有对比模型强制共享相同预算）。"""

    epochs: int = 120
    batch_size: int = 128
    grad_accum_steps: int = 1
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.05
    momentum: float = 0.9
    warmup_epochs: int = 5
    min_lr: float = 1e-5
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    use_amp: bool = True
    early_stopping_patience: int = 0
    seed: int = 42
    resume: bool = True


@dataclass
class DistillConfig:
    """可选知识蒸馏配置：L_KD = (1-alpha)*L_CE + alpha*T^2*KL(p_t || p_s)。"""

    enabled: bool = False
    teacher_model: str = "resnet18_cifar"
    teacher_checkpoint: str = ""
    temperature: float = 4.0
    alpha: float = 0.5


@dataclass
class OutputConfig:
    """输出目录与实验标识配置。"""

    output_dir: str = "results/raw"
    experiment_name: str = "default"


@dataclass
class ExperimentConfig:
    """顶层完整实验配置。"""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        """执行运行时参数合法性检查，避免静默错误。"""
        if self.model.name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model={self.model.name!r}. "
                f"Expected one of {SUPPORTED_MODELS}."
            )
        if not 0.0 < self.data.val_ratio < 0.5:
            raise ValueError(
                f"val_ratio must be in (0, 0.5), got {self.data.val_ratio}."
            )
        if self.train.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.train.epochs}.")
        if self.train.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.train.batch_size}.")
        if self.train.grad_accum_steps < 1:
            raise ValueError(
                f"grad_accum_steps must be >= 1, got {self.train.grad_accum_steps}."
            )
        if self.train.optimizer.lower() not in {"adamw", "sgd"}:
            raise ValueError(
                f"optimizer must be 'adamw' or 'sgd', got {self.train.optimizer!r}."
            )
        if self.distill.enabled:
            if not 0.0 <= self.distill.alpha <= 1.0:
                raise ValueError(
                    f"distill.alpha must be in [0, 1], got {self.distill.alpha}."
                )
            if self.distill.temperature <= 0.0:
                raise ValueError(
                    f"distill.temperature must be > 0, got {self.distill.temperature}."
                )
            if not self.distill.teacher_checkpoint:
                raise ValueError(
                    "distill.teacher_checkpoint is required when distill.enabled=True."
                )

    def to_dict(self) -> dict[str, Any]:
        """转换为纯字典，便于序列化保存。"""
        return asdict(self)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(raw.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def load_config(path: Path) -> ExperimentConfig:
    """从 YAML 文件加载并校验实验配置。

    Args:
        path: YAML 配置文件路径。

    Returns:
        校验通过的 ExperimentConfig 实例。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 配置字段非法。
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config YAML must be a mapping, got {type(raw).__name__}")

    cfg = ExperimentConfig(
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        train=_merge_dataclass(TrainConfig, raw.get("train")),
        distill=_merge_dataclass(DistillConfig, raw.get("distill")),
        output=_merge_dataclass(OutputConfig, raw.get("output")),
    )
    cfg.validate()
    return cfg


def save_config(cfg: ExperimentConfig, path: Path) -> None:
    """将完整实验配置写入 YAML 文件以保障可追溯性。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
