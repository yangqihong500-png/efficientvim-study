"""统一训练器：供所有基线、课程规模 EfficientViM、消融与知识蒸馏实验共享。

保证全部对比模型使用完全一致的训练循环、调度器、混合精度与早停逻辑，
并支持完整断点恢复（模型、优化器、调度器、scaler 与随机状态）。
"""

from __future__ import annotations

import csv
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from efficientvim_study.config import ExperimentConfig, save_config
from efficientvim_study.data import build_cifar100_loaders
from efficientvim_study.metrics import knowledge_distillation_loss, topk_accuracy
from efficientvim_study.models import build_model
from efficientvim_study.utils import (
    count_parameters,
    get_device,
    get_git_commit,
    seed_everything,
    setup_logging,
)

logger = logging.getLogger(__name__)


def _build_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    opt_name = cfg.train.optimizer.lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
    if opt_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.train.lr,
            momentum=cfg.train.momentum,
            weight_decay=cfg.train.weight_decay,
            nesterov=True,
        )
    raise ValueError(f"Unsupported optimizer: {cfg.train.optimizer}")


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer, cfg: ExperimentConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    total_epochs = cfg.train.epochs
    warmup_epochs = min(cfg.train.warmup_epochs, max(total_epochs - 1, 0))
    min_ratio = cfg.train.min_lr / max(cfg.train.lr, 1e-12)

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _load_teacher_model(
    cfg: ExperimentConfig, device: torch.device
) -> nn.Module | None:
    if not cfg.distill.enabled:
        return None
    ckpt_path = Path(cfg.distill.teacher_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    teacher = build_model(
        cfg.distill.teacher_model, num_classes=cfg.model.num_classes
    ).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = payload["model_state"] if "model_state" in payload else payload
    teacher.load_state_dict(state_dict)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    logger.info(
        "Loaded frozen KD teacher '%s' from %s (T=%.2f, alpha=%.2f)",
        cfg.distill.teacher_model,
        ckpt_path,
        cfg.distill.temperature,
        cfg.distill.alpha,
    )
    return teacher


def _capture_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: dict[str, Any]) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    # torch.load(..., map_location="cuda") 会把 ByteTensor 搬到 GPU，
    # 而 set_rng_state 严格要求 CPU uint8 ByteTensor，必须显式转回 CPU。
    cpu_state = states["torch_cpu"].detach().cpu().to(torch.uint8)
    torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and "torch_cuda" in states:
        cuda_states = [s.detach().cpu().to(torch.uint8) for s in states["torch_cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cfg: ExperimentConfig,
    teacher: nn.Module | None = None,
) -> tuple[float, float]:
    model.train()
    amp_enabled = cfg.train.use_amp and device.type == "cuda"
    accum = cfg.train.grad_accum_steps

    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0
    optimizer.zero_grad(set_to_none=True)

    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(images)
                loss = knowledge_distillation_loss(
                    student_logits=logits,
                    teacher_logits=teacher_logits,
                    targets=targets,
                    temperature=cfg.distill.temperature,
                    alpha=cfg.distill.alpha,
                    label_smoothing=cfg.train.label_smoothing,
                )
            else:
                loss = F.cross_entropy(
                    logits, targets, label_smoothing=cfg.train.label_smoothing
                )
            scaled_loss = loss / accum

        scaler.scale(scaled_loss).backward()
        is_last = step == len(loader)
        if step % accum == 0 or is_last:
            if cfg.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_size = targets.shape[0]
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        total_correct += (preds == targets).sum().item()
        total_samples += batch_size

    return total_loss / max(1, total_samples), 100.0 * total_correct / max(
        1, total_samples
    )


@torch.no_grad()
def _validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float]:
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
        accs = topk_accuracy(logits, targets, topk=(1, 5))
        bs = targets.shape[0]
        total_loss += loss.item() * bs
        total_top1 += accs[1] * bs
        total_top5 += accs[5] * bs
        total_samples += bs

    denom = max(1, total_samples)
    return total_loss / denom, total_top1 / denom, total_top5 / denom


def _write_history_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_experiment(
    cfg: ExperimentConfig,
    train_loader: DataLoader | None = None,
    val_loader: DataLoader | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """执行完整训练流程并保存可追溯日志、权重与汇总指标。

    Args:
        cfg: 校验通过的实验配置。
        train_loader: 可选自定义训练 DataLoader（测试用）；None 时自动加载 CIFAR-100。
        val_loader: 可选自定义验证 DataLoader（测试用）。
        device: 可选目标设备；None 时自动优先 CUDA。

    Returns:
        包含最佳验证集指标、参数量、时长与显存峰值的汇总字典。
    """
    cfg.validate()
    run_dir = (
        Path(cfg.output.output_dir)
        / f"{cfg.output.experiment_name}_seed{cfg.train.seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=run_dir / "train.log")
    save_config(cfg, run_dir / "config.yaml")

    seed_everything(cfg.train.seed)
    target_device = device if device is not None else get_device(prefer_cuda=True)

    if train_loader is None or val_loader is None:
        train_loader, val_loader, _, _ = build_cifar100_loaders(cfg)

    model = build_model(cfg.model.name, num_classes=cfg.model.num_classes).to(
        target_device
    )
    teacher = _load_teacher_model(cfg, target_device)
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_lr_scheduler(optimizer, cfg)
    amp_enabled = cfg.train.use_amp and target_device.type == "cuda"
    scaler = torch.amp.GradScaler(device=target_device.type, enabled=amp_enabled)

    params_count = count_parameters(model)
    git_commit = get_git_commit()
    last_ckpt_path = run_dir / "last_checkpoint.pt"
    best_ckpt_path = run_dir / "best_model.pt"

    start_epoch = 1
    best_val_top1 = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict[str, Any]] = []

    if cfg.train.resume and last_ckpt_path.exists():
        ckpt = torch.load(
            last_ckpt_path, map_location=target_device, weights_only=False
        )
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_top1 = float(ckpt["best_val_top1"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_without_improve = int(ckpt.get("epochs_without_improve", 0))
        history = list(ckpt.get("history", []))
        if "rng_states" in ckpt:
            _restore_rng_states(ckpt["rng_states"])
        logger.info(
            "Resumed from %s at epoch %d (best_val_top1=%.2f%%)",
            last_ckpt_path,
            start_epoch,
            best_val_top1,
        )

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)

    logger.info(
        "Start training model=%s params=%.2fM seed=%d device=%s amp=%s commit=%s",
        cfg.model.name,
        params_count / 1e6,
        cfg.train.seed,
        target_device,
        amp_enabled,
        git_commit,
    )
    train_start = time.perf_counter()

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        ep_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_top1 = _train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=target_device,
            cfg=cfg,
            teacher=teacher,
        )
        val_loss, val_top1, val_top5 = _validate_one_epoch(
            model=model,
            loader=val_loader,
            device=target_device,
            use_amp=cfg.train.use_amp,
        )
        scheduler.step()
        ep_sec = time.perf_counter() - ep_start

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(train_loss, 5),
            "train_top1": round(train_top1, 4),
            "val_loss": round(val_loss, 5),
            "val_top1": round(val_top1, 4),
            "val_top5": round(val_top5, 4),
            "epoch_time_sec": round(ep_sec, 3),
        }
        history.append(row)
        _write_history_csv(history, run_dir / "history.csv")

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "model_name": cfg.model.name,
                    "num_classes": cfg.model.num_classes,
                    "git_commit": git_commit,
                    "seed": cfg.train.seed,
                    "best_epoch": best_epoch,
                    "best_val_top1": best_val_top1,
                    "config": cfg.to_dict(),
                    "model_state": model.state_dict(),
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_val_top1": best_val_top1,
                "epochs_without_improve": epochs_without_improve,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "history": history,
                "rng_states": _capture_rng_states(),
            },
            last_ckpt_path,
        )

        logger.info(
            "Epoch %03d/%03d | lr=%.6f | train_loss=%.4f top1=%.2f%% | "
            "val_loss=%.4f top1=%.2f%% top5=%.2f%% | best=%.2f%% (ep %d) | %.1fs",
            epoch,
            cfg.train.epochs,
            current_lr,
            train_loss,
            train_top1,
            val_loss,
            val_top1,
            val_top5,
            best_val_top1,
            best_epoch,
            ep_sec,
        )

        if (
            cfg.train.early_stopping_patience > 0
            and epochs_without_improve >= cfg.train.early_stopping_patience
        ):
            logger.info(
                "Early stopping triggered at epoch %d (patience=%d).",
                epoch,
                cfg.train.early_stopping_patience,
            )
            break

    total_time_sec = time.perf_counter() - train_start
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(target_device) / (1024**2)
        if target_device.type == "cuda"
        else 0.0
    )
    gpu_name = (
        torch.cuda.get_device_name(target_device)
        if target_device.type == "cuda"
        else "CPU"
    )

    summary = {
        "experiment_name": cfg.output.experiment_name,
        "model_name": cfg.model.name,
        "seed": cfg.train.seed,
        "git_commit": git_commit,
        "torch_version": torch.__version__,
        "device": gpu_name,
        "use_amp": amp_enabled,
        "distill_enabled": cfg.distill.enabled,
        "params_count": params_count,
        "params_m": round(params_count / 1e6, 4),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_top1": round(best_val_top1, 4),
        "total_train_time_sec": round(total_time_sec, 2),
        "peak_gpu_mem_mb": round(peak_mem_mb, 2),
        "best_checkpoint": str(best_ckpt_path),
    }
    (run_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Finished training. Summary saved to %s", run_dir / "train_summary.json"
    )
    return summary
