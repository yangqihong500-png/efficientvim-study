"""GPU / CPU 系统效率基准测量模块（直接检验假设 H3）。

严格遵循指导书项目 1 步骤 6：
- 测量前预热 50–100 次；
- 每次计时前后执行 torch.cuda.synchronize()；
- 固定输入分辨率、批大小与精度格式；
- 同时统计参数量、FLOPs（若已安装 fvcore）、峰值推理显存、延迟与吞吐。
"""

from __future__ import annotations

import csv
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from efficientvim_study.models import SUPPORTED_MODELS, build_model
from efficientvim_study.utils import count_parameters, get_device, get_git_commit

logger = logging.getLogger(__name__)


def _estimate_flops_m(
    model: torch.nn.Module, image_size: int, device: torch.device
) -> float | None:
    """使用 fvcore 估算单张图像前向 FLOPs（单位 M）；未安装时返回 None。"""
    try:
        from fvcore.nn import FlopCountAnalysis  # noqa: PLC0415
    except ImportError:
        return None

    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    model.eval()
    with torch.no_grad():
        flops = FlopCountAnalysis(model, (dummy,))
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        return round(float(flops.total()) / 1e6, 2)


@torch.no_grad()
def benchmark_single_setting(
    model_name: str,
    image_size: int,
    batch_size: int,
    precision: str = "fp32",
    warmup_iters: int = 50,
    measure_iters: int = 100,
    num_classes: int = 100,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """在固定分辨率、批大小与精度下测量单个模型的推理效率指标。"""
    if precision not in {"fp32", "fp16"}:
        raise ValueError(f"precision must be 'fp32' or 'fp16', got {precision!r}")

    target_device = device if device is not None else get_device(prefer_cuda=True)
    use_amp = precision == "fp16" and target_device.type == "cuda"

    model = build_model(model_name, num_classes=num_classes).to(target_device).eval()
    params_m = round(count_parameters(model) / 1e6, 4)
    flops_m = _estimate_flops_m(model, image_size=image_size, device=target_device)

    dummy = torch.randn(batch_size, 3, image_size, image_size, device=target_device)

    for _ in range(warmup_iters):
        with torch.amp.autocast(device_type=target_device.type, enabled=use_amp):
            _ = model(dummy)

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
        torch.cuda.reset_peak_memory_stats(target_device)

    start = time.perf_counter()
    for _ in range(measure_iters):
        with torch.amp.autocast(device_type=target_device.type, enabled=use_amp):
            _ = model(dummy)
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - start

    batch_latency_ms = (elapsed / measure_iters) * 1000.0
    per_img_latency_ms = batch_latency_ms / batch_size
    throughput_img_s = (batch_size * measure_iters) / max(elapsed, 1e-9)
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

    return {
        "model_name": model_name,
        "device": gpu_name,
        "git_commit": get_git_commit(),
        "image_size": image_size,
        "batch_size": batch_size,
        "precision": "fp16" if use_amp else "fp32",
        "params_m": params_m,
        "flops_m": flops_m,
        "batch_latency_ms": round(batch_latency_ms, 4),
        "latency_ms_per_img": round(per_img_latency_ms, 4),
        "throughput_img_s": round(throughput_img_s, 2),
        "peak_mem_mb": round(peak_mem_mb, 2),
        "warmup_iters": warmup_iters,
        "measure_iters": measure_iters,
    }


def run_benchmark_suite(
    model_names: Sequence[str] = SUPPORTED_MODELS,
    image_sizes: Sequence[int] = (32,),
    batch_sizes: Sequence[int] = (1, 16, 64, 128),
    precision: str = "fp32",
    warmup_iters: int = 50,
    measure_iters: int = 100,
    output_dir: Path = Path("results/benchmarks"),
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """批量运行多模型 × 多分辨率 × 多批大小效率基准并导出 CSV/JSON。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for model_name in model_names:
        for size in image_sizes:
            for bs in batch_sizes:
                row = benchmark_single_setting(
                    model_name=model_name,
                    image_size=size,
                    batch_size=bs,
                    precision=precision,
                    warmup_iters=warmup_iters,
                    measure_iters=measure_iters,
                    device=device,
                )
                rows.append(row)
                logger.info(
                    "Bench %-32s | %dx%d bs=%3d %s | %.2fM params | "
                    "lat=%.3f ms/img | thr=%.1f img/s | mem=%.1f MB",
                    model_name,
                    size,
                    size,
                    bs,
                    row["precision"],
                    row["params_m"],
                    row["latency_ms_per_img"],
                    row["throughput_img_s"],
                    row["peak_mem_mb"],
                )

    csv_path = output_dir / f"benchmark_{precision}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / f"benchmark_{precision}.json"
    json_path.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rows
