"""端到端冒烟测试：不依赖完整数据集，快速验证训练->断点续训->评估->基准全链路。"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from efficientvim_study.benchmark import run_benchmark_suite
from efficientvim_study.config import ExperimentConfig
from efficientvim_study.evaluate import evaluate_checkpoint
from efficientvim_study.train import (
    _capture_rng_states,
    _restore_rng_states,
    train_experiment,
)


def _make_synthetic_loader(
    num_samples: int = 8, num_classes: int = 10, batch_size: int = 4
) -> DataLoader:
    torch.manual_seed(0)
    images = torch.randn(num_samples, 3, 32, 32)
    labels = torch.arange(num_samples) % num_classes
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size)


def test_end_to_end_train_resume_evaluate_and_benchmark(tmp_path: Path) -> None:
    """在 CPU 小样本上完整跑通训练、断点续训、评估导出与基准测速。"""
    train_loader = _make_synthetic_loader(num_samples=8, num_classes=10)
    val_loader = _make_synthetic_loader(num_samples=4, num_classes=10)
    test_loader = _make_synthetic_loader(num_samples=6, num_classes=10)

    cfg = ExperimentConfig()
    cfg.model.name = "efficientvim_cifar_mini"
    cfg.model.num_classes = 10
    cfg.train.epochs = 1
    cfg.train.batch_size = 4
    cfg.train.use_amp = False
    cfg.train.seed = 42
    cfg.train.resume = True
    cfg.output.output_dir = str(tmp_path / "raw")
    cfg.output.experiment_name = "smoke_mini"

    cpu = torch.device("cpu")
    summary_ep1 = train_experiment(
        cfg, train_loader=train_loader, val_loader=val_loader, device=cpu
    )
    assert summary_ep1["epochs_completed"] == 1
    run_dir = tmp_path / "raw" / "smoke_mini_seed42"
    best_ckpt = run_dir / "best_model.pt"
    assert best_ckpt.exists()
    assert (run_dir / "history.csv").exists()
    assert (run_dir / "train_summary.json").exists()

    # 测试断点恢复：把目标轮数增加到 2，应接着第 2 轮继续训练
    cfg.train.epochs = 2
    summary_ep2 = train_experiment(
        cfg, train_loader=train_loader, val_loader=val_loader, device=cpu
    )
    assert summary_ep2["epochs_completed"] == 2

    # 测试无偏评估及误差分析产物导出
    eval_summary = evaluate_checkpoint(
        cfg=cfg,
        checkpoint_path=best_ckpt,
        split="test",
        loader=test_loader,
        class_names=[f"c{i}" for i in range(10)],
        device=cpu,
    )
    assert eval_summary["num_samples"] == 6
    assert (run_dir / "eval_test_predictions.csv").exists()
    assert (run_dir / "eval_test_per_class.csv").exists()
    assert (run_dir / "eval_test_confusion_matrix.npy").exists()
    saved_eval = json.loads((run_dir / "eval_test_summary.json").read_text("utf-8"))
    assert saved_eval["split"] == "test"

    # 测试基准测量导出
    bench_dir = tmp_path / "bench"
    rows = run_benchmark_suite(
        model_names=("efficientvim_cifar_mini",),
        image_sizes=(32,),
        batch_sizes=(1, 2),
        precision="fp32",
        warmup_iters=1,
        measure_iters=2,
        output_dir=bench_dir,
        device=cpu,
    )
    assert len(rows) == 2
    assert (bench_dir / "benchmark_fp32.csv").exists()
    assert (bench_dir / "benchmark_fp32.json").exists()


def test_restore_rng_states_casts_non_byte_tensor_safely() -> None:
    """回归测试：确保断点恢复时 RNG 状态强制转为 CPU ByteTensor 不报 TypeError。"""
    states = _capture_rng_states()
    # 模拟异常 dtype 状态，验证 _restore_rng_states 能安全转回 uint8 ByteTensor
    states["torch_cpu"] = states["torch_cpu"].to(torch.int64)
    _restore_rng_states(states)
    assert torch.get_rng_state().dtype == torch.uint8
