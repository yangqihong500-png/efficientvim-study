"""汇总实验原始 JSON/CSV 与测速结果，生成主表和论文插图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("P1_Baseline_MobileNetV3Small", "MobileNetV3-Small", "mobilenet_v3_small_cifar"),
    ("P1_EfficientViM_Mini", "EfficientViM-Mini", "efficientvim_cifar_mini"),
    (
        "P1_KD_EfficientViM_Mini",
        "EfficientViM-Mini + KD",
        "efficientvim_cifar_mini",
    ),
    ("P1_EfficientViM_M1", "EfficientViM-M1", "efficientvim_cifar_m1"),
    (
        "P1_Ablation_ConvEquiv",
        "Ablation: ConvEquiv",
        "efficientvim_cifar_m1_conv_equiv",
    ),
    ("P1_Baseline_ResNet18", "ResNet-18", "resnet18_cifar"),
)

COLORS: dict[str, str] = {
    "MobileNetV3-Small": "#4C72B0",
    "EfficientViM-Mini": "#DD8452",
    "EfficientViM-Mini + KD": "#C44E52",
    "EfficientViM-M1": "#8172B3",
    "Ablation: ConvEquiv": "#937860",
    "ResNet-18": "#55A868",
}


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="汇总原始训练、测试与基准测速结果并生成论文表格和高清图表。"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("results/raw"),
        help="原始单次实验目录（默认：results/raw）。",
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=Path("results/benchmarks"),
        help="GPU 基准测速目录（默认：results/benchmarks）。",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/summary"),
        help="汇总表与图表输出目录（默认：results/summary）。",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 1024, 2026],
        help="参与统计汇总的随机种子列表。",
    )
    return parser.parse_args()


def _fmt_mean_std(values: list[float], decimals: int = 2) -> str:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return "N/A"
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def _load_benchmark_df(bench_dir: Path, precision: str = "fp32") -> pd.DataFrame | None:
    dfs = []
    for candidate in (
        bench_dir / f"benchmark_{precision}.csv",
        bench_dir.parent / "benchmarks_res" / f"benchmark_{precision}.csv",
    ):
        if candidate.exists():
            dfs.append(pd.read_csv(candidate))
    if not dfs:
        return None
    return (
        pd.concat(dfs, ignore_index=True)
        .drop_duplicates(
            subset=["model_name", "image_size", "batch_size", "precision"],
            keep="last",
        )
        .reset_index(drop=True)
    )


def collect_runs(
    raw_dir: Path, seeds: list[int]
) -> tuple[pd.DataFrame, dict[str, list[pd.DataFrame]]]:
    """收集全部单次实验的训练、测试指标及逐轮历史曲线。"""
    records: list[dict[str, Any]] = []
    histories: dict[str, list[pd.DataFrame]] = {}

    for exp_prefix, label, model_name in EXPERIMENT_SPECS:
        histories[label] = []
        for seed in seeds:
            run_dir = raw_dir / f"{exp_prefix}_seed{seed}"
            train_json = run_dir / "train_summary.json"
            hist_csv = run_dir / "history.csv"
            if not train_json.exists() or not hist_csv.exists():
                continue

            t_sum = json.loads(train_json.read_text(encoding="utf-8"))
            hist_df = pd.read_csv(hist_csv)
            histories[label].append(hist_df)

            # 从 history.csv 累加全部轮次时长，修正断点续训仅记后半程的口径
            full_train_sec = float(hist_df["epoch_time_sec"].sum())
            final_train_top1 = float(hist_df["train_top1"].iloc[-1])

            eval_json = run_dir / "eval_test_summary.json"
            test_top1 = np.nan
            test_top5 = np.nan
            test_loss = np.nan
            if eval_json.exists():
                e_sum = json.loads(eval_json.read_text(encoding="utf-8"))
                test_top1 = float(e_sum["top1"])
                test_top5 = float(e_sum["top5"])
                test_loss = float(e_sum["loss"])

            records.append(
                {
                    "exp_prefix": exp_prefix,
                    "label": label,
                    "model_name": model_name,
                    "seed": seed,
                    "params_m": float(t_sum["params_m"]),
                    "best_epoch": int(t_sum["best_epoch"]),
                    "final_train_top1": final_train_top1,
                    "val_top1": float(t_sum["best_val_top1"]),
                    "test_top1": test_top1,
                    "test_top5": test_top5,
                    "test_loss": test_loss,
                    "train_time_min": full_train_sec / 60.0,
                    "peak_train_mem_mb": float(t_sum["peak_gpu_mem_mb"]),
                }
            )
    return pd.DataFrame(records), histories


def build_summary_table(
    runs_df: pd.DataFrame, bench_fp32: pd.DataFrame | None
) -> pd.DataFrame:
    """按模型聚合 3 种子均值±标准差并合并基准效率指标。"""
    rows: list[dict[str, Any]] = []
    for exp_prefix, label, model_name in EXPERIMENT_SPECS:
        sub = runs_df[runs_df["exp_prefix"] == exp_prefix]
        if sub.empty:
            continue

        flops_m = np.nan
        lat_bs1 = np.nan
        thr_bs128 = np.nan
        inf_mem_bs128 = np.nan
        if bench_fp32 is not None:
            b32 = bench_fp32[
                (bench_fp32["model_name"] == model_name)
                & (bench_fp32["image_size"] == 32)
            ]
            b_bs1 = b32[b32["batch_size"] == 1]
            b_bs128 = b32[b32["batch_size"] == 128]
            if not b_bs1.empty:
                flops_m = float(b_bs1["flops_m"].iloc[0])
                lat_bs1 = float(b_bs1["latency_ms_per_img"].iloc[0])
            if not b_bs128.empty:
                thr_bs128 = float(b_bs128["throughput_img_s"].iloc[0])
                inf_mem_bs128 = float(b_bs128["peak_mem_mb"].iloc[0])

        test_vals = sub["test_top1"].dropna().tolist()
        test5_vals = sub["test_top5"].dropna().tolist()
        rows.append(
            {
                "Method": label,
                "Model": model_name,
                "Seeds": len(sub),
                "Params (M)": round(float(sub["params_m"].mean()), 2),
                "FLOPs@32 (M)": round(flops_m, 1) if np.isfinite(flops_m) else np.nan,
                "Val Top-1 (%)": _fmt_mean_std(sub["val_top1"].tolist()),
                "Test Top-1 (%)": _fmt_mean_std(test_vals),
                "Test Top-5 (%)": _fmt_mean_std(test5_vals),
                "Test Top-1 Mean": float(np.mean(test_vals)) if test_vals else np.nan,
                "Test Top-1 Std": (
                    float(np.std(test_vals, ddof=1)) if len(test_vals) > 1 else 0.0
                ),
                "Train Time (min/seed)": _fmt_mean_std(
                    sub["train_time_min"].tolist(), decimals=1
                ),
                "Train Peak Mem (MB)": round(float(sub["peak_train_mem_mb"].mean()), 1),
                "BS=1 Latency (ms)": (
                    round(lat_bs1, 3) if np.isfinite(lat_bs1) else np.nan
                ),
                "BS=128 Throughput (img/s)": (
                    round(thr_bs128, 1) if np.isfinite(thr_bs128) else np.nan
                ),
                "Infer Peak Mem@128 (MB)": (
                    round(inf_mem_bs128, 1) if np.isfinite(inf_mem_bs128) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_training_curves(
    histories: dict[str, list[pd.DataFrame]], out_dir: Path
) -> None:
    """绘制 3 种子均值±标准差训练/验证准确率曲线，直观展示泛化差距。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    for label, dfs in histories.items():
        if not dfs:
            continue
        epochs = dfs[0]["epoch"].to_numpy()
        color = COLORS.get(label, "#333333")

        val_mat = np.stack([df["val_top1"].to_numpy() for df in dfs], axis=0)
        train_mat = np.stack([df["train_top1"].to_numpy() for df in dfs], axis=0)

        val_mean, val_std = val_mat.mean(axis=0), val_mat.std(axis=0, ddof=1)
        tr_mean, tr_std = train_mat.mean(axis=0), train_mat.std(axis=0, ddof=1)

        axes[0].plot(epochs, val_mean, label=label, color=color, linewidth=1.8)
        axes[0].fill_between(
            epochs, val_mean - val_std, val_mean + val_std, color=color, alpha=0.14
        )
        axes[1].plot(epochs, tr_mean, label=label, color=color, linewidth=1.6)
        axes[1].fill_between(
            epochs, tr_mean - tr_std, tr_mean + tr_std, color=color, alpha=0.12
        )

    axes[0].set_title("CIFAR-100 Validation Top-1 Accuracy (3 Seeds Mean ± Std)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Top-1 Accuracy (%) ↑")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_title("CIFAR-100 Training Top-1 Accuracy (Overfitting Diagnostic)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training Top-1 Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_training_curves.png", dpi=300)
    plt.close(fig)


def plot_pareto_frontier(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """绘制精度-参数量与精度-延迟双子图 Pareto 散点图（带 3 种子误差条）。"""
    valid = summary_df.dropna(subset=["Test Top-1 Mean"])
    if valid.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # 为相近散点配置专属文字偏移，避免标签重叠
    offsets_params: dict[str, tuple[int, int]] = {
        "MobileNetV3-Small": (9, -3),
        "EfficientViM-Mini": (9, -12),
        "EfficientViM-Mini + KD": (9, 9),
        "EfficientViM-M1": (9, -10),
        "Ablation: ConvEquiv": (-96, 10),
        "ResNet-18": (-64, -4),
    }
    offsets_lat: dict[str, tuple[int, int]] = {
        "ResNet-18": (9, -3),
        "MobileNetV3-Small": (9, -3),
        "Ablation: ConvEquiv": (-102, 12),
        "EfficientViM-M1": (-28, 22),
        "EfficientViM-Mini + KD": (-128, 2),
        "EfficientViM-Mini": (-110, -20),
    }

    # 左图：Test Top-1 vs Params (M)
    for _, row in valid.iterrows():
        label = str(row["Method"])
        axes[0].errorbar(
            row["Params (M)"],
            row["Test Top-1 Mean"],
            yerr=row["Test Top-1 Std"],
            fmt="o",
            markersize=8,
            capsize=4,
            color=COLORS.get(label, "#333333"),
            label=label,
        )
        axes[0].annotate(
            label,
            (row["Params (M)"], row["Test Top-1 Mean"]),
            textcoords="offset points",
            xytext=offsets_params.get(label, (6, 4)),
            fontsize=8.2,
        )

    # 标记 Pareto 前沿（参数越少、精度越高）
    sorted_p = valid.sort_values("Params (M)")
    pareto_x, pareto_y = [], []
    best_acc = -1.0
    for _, row in sorted_p.iterrows():
        if row["Test Top-1 Mean"] > best_acc:
            best_acc = float(row["Test Top-1 Mean"])
            pareto_x.append(float(row["Params (M)"]))
            pareto_y.append(best_acc)
    axes[0].plot(
        pareto_x, pareto_y, "--", color="black", alpha=0.6, label="Pareto Frontier"
    )
    axes[0].set_title("Accuracy vs. Parameters on CIFAR-100 (Test, n=3)")
    axes[0].set_xlabel("Parameters (M) ↓")
    axes[0].set_ylabel("Test Top-1 Accuracy (%) ↑")
    axes[0].set_xlim(0.8, 12.6)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # 右图：Test Top-1 vs BS=1 Latency (ms)
    valid_lat = valid.dropna(subset=["BS=1 Latency (ms)"])
    if not valid_lat.empty:
        arrow_labels = {
            "EfficientViM-M1",
            "EfficientViM-Mini + KD",
            "EfficientViM-Mini",
        }
        for _, row in valid_lat.iterrows():
            label = str(row["Method"])
            axes[1].errorbar(
                row["BS=1 Latency (ms)"],
                row["Test Top-1 Mean"],
                yerr=row["Test Top-1 Std"],
                fmt="s",
                markersize=8,
                capsize=4,
                color=COLORS.get(label, "#333333"),
                label=label,
            )
            arrow_kw = (
                {"arrowstyle": "-", "color": "#888888", "lw": 0.75}
                if label in arrow_labels
                else None
            )
            axes[1].annotate(
                label,
                (row["BS=1 Latency (ms)"], row["Test Top-1 Mean"]),
                textcoords="offset points",
                xytext=offsets_lat.get(label, (6, 4)),
                fontsize=8.2,
                arrowprops=arrow_kw,
            )
        axes[1].set_title("Accuracy vs. Batch-1 Latency (RTX 4050 FP32, 32x32, n=3)")
        axes[1].set_xlabel("Batch-1 Latency (ms/img) ↓")
        axes[1].set_ylabel("Test Top-1 Accuracy (%) ↑")
        axes[1].set_xlim(2.5, 17.5)
        axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_pareto_frontier.png", dpi=300)
    plt.close(fig)


def plot_efficiency_curves(bench_fp32: pd.DataFrame | None, out_dir: Path) -> None:
    """绘制多 batch 吞吐曲线与多分辨率延迟对比（直接检验 H3）。"""
    if bench_fp32 is None or bench_fp32.empty:
        return

    model_to_label = {m: lbl for _, lbl, m in EXPERIMENT_SPECS if "+ KD" not in lbl}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    # 左图：32x32 下不同 batch size 吞吐曲线
    b32 = bench_fp32[bench_fp32["image_size"] == 32]
    for m_name, lbl in model_to_label.items():
        sub = b32[b32["model_name"] == m_name].sort_values("batch_size")
        if sub.empty:
            continue
        axes[0].plot(
            sub["batch_size"],
            sub["throughput_img_s"],
            marker="o",
            linewidth=2.0,
            label=lbl,
            color=COLORS.get(lbl, "#333333"),
        )
    axes[0].set_title("Throughput vs. Batch Size (RTX 4050 FP32, 32x32)")
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Throughput (images/sec) ↑")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([1, 16, 64, 128])
    axes[0].set_xticklabels(["1", "16", "64", "128"])
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    # 右图：不同输入分辨率（32/64/128/224）下 batch-1 延迟对比
    b_bs1 = bench_fp32[bench_fp32["batch_size"] == 1]
    for m_name, lbl in model_to_label.items():
        sub = b_bs1[b_bs1["model_name"] == m_name].sort_values("image_size")
        if sub.empty:
            continue
        axes[1].plot(
            sub["image_size"],
            sub["latency_ms_per_img"],
            marker="s",
            linewidth=2.0,
            label=lbl,
            color=COLORS.get(lbl, "#333333"),
        )
    axes[1].set_title("Batch-1 Latency vs. Input Resolution (RTX 4050 FP32)")
    axes[1].set_xlabel("Input Resolution (H = W, px)")
    axes[1].set_ylabel("Batch-1 Latency (ms/img) ↓")
    axes[1].set_xticks([32, 64, 128, 224])
    axes[1].set_xticklabels(["32", "64", "128", "224"])
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_efficiency_batch_and_resolution.png", dpi=300)
    plt.close(fig)


def plot_ablation_and_kd(runs_df: pd.DataFrame, out_dir: Path) -> None:
    """绘制 H2 消融（M1 vs ConvEquiv）与 KD 拓展（Mini vs Mini+KD）3 种子柱状图。"""
    valid = runs_df.dropna(subset=["test_top1"])
    if valid.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)
    groups = [
        (
            axes[0],
            ["EfficientViM-M1", "Ablation: ConvEquiv"],
            "H2 Ablation: HSM-SSD (5.94M) vs. ConvEquiv (5.86M) (n=3)",
        ),
        (
            axes[1],
            ["EfficientViM-Mini", "EfficientViM-Mini + KD"],
            "Extension: Knowledge Distillation on Mini (2.24M) (n=3)",
        ),
    ]

    for ax, labels, title in groups:
        means, stds, colors_list, x_pos = [], [], [], np.arange(len(labels))
        for idx, lbl in enumerate(labels):
            vals = valid[valid["label"] == lbl]["test_top1"].to_numpy()
            means.append(float(vals.mean()) if vals.size else 0.0)
            stds.append(float(vals.std(ddof=1)) if vals.size > 1 else 0.0)
            colors_list.append(COLORS.get(lbl, "#666666"))
            if vals.size:
                ax.scatter(
                    np.full(vals.shape, idx),
                    vals,
                    color="black",
                    zorder=5,
                    s=32,
                    label="Individual seeds" if idx == 0 else None,
                )
        ax.bar(
            x_pos,
            means,
            yerr=stds,
            capsize=6,
            width=0.5,
            color=colors_list,
            alpha=0.82,
        )
        for idx, (m, s) in enumerate(zip(means, stds, strict=True)):
            ax.text(
                idx,
                m + s + 0.35,
                f"{m:.2f}±{s:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylabel("Test Top-1 Accuracy (%) ↑")
        ax.set_ylim(max(0.0, min(means) - 4.0), max(means) + 3.0)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_ablation_and_kd.png", dpi=300)
    plt.close(fig)


def analyze_per_class_errors(
    raw_dir: Path, seeds: list[int], out_dir: Path
) -> pd.DataFrame | None:
    """对比 EfficientViM-M1 与基线的逐类测试准确率，定位改进与差距最大类别。"""

    def _mean_per_class(exp_prefix: str) -> pd.DataFrame | None:
        dfs = []
        for seed in seeds:
            p = raw_dir / f"{exp_prefix}_seed{seed}" / "eval_test_per_class.csv"
            if p.exists():
                dfs.append(pd.read_csv(p))
        if not dfs:
            return None
        merged = pd.concat(dfs, ignore_index=True)
        return (
            merged.groupby(["class_id", "class_name"], as_index=False)["accuracy"]
            .mean()
            .rename(columns={"accuracy": f"{exp_prefix}_acc"})
        )

    m1_df = _mean_per_class("P1_EfficientViM_M1")
    rn_df = _mean_per_class("P1_Baseline_ResNet18")
    mv_df = _mean_per_class("P1_Baseline_MobileNetV3Small")
    if m1_df is None or rn_df is None or mv_df is None:
        return None

    comp = m1_df.merge(rn_df, on=["class_id", "class_name"]).merge(
        mv_df, on=["class_id", "class_name"]
    )
    comp["diff_m1_vs_resnet"] = (
        comp["P1_EfficientViM_M1_acc"] - comp["P1_Baseline_ResNet18_acc"]
    )
    comp["diff_m1_vs_mobilenet"] = (
        comp["P1_EfficientViM_M1_acc"] - comp["P1_Baseline_MobileNetV3Small_acc"]
    )
    comp.sort_values("diff_m1_vs_mobilenet", ascending=False).to_csv(
        out_dir / "per_class_comparison.csv", index=False
    )

    # 绘图：M1 相比 MobileNetV3 提升最大的 8 类 vs 相比 ResNet-18 差距最大的 8 类
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)

    top_gain = comp.nlargest(8, "diff_m1_vs_mobilenet").sort_values(
        "diff_m1_vs_mobilenet"
    )
    bars_l = axes[0].barh(
        top_gain["class_name"],
        top_gain["diff_m1_vs_mobilenet"],
        color="#55A868",
        alpha=0.85,
    )
    for bar, val in zip(bars_l, top_gain["diff_m1_vs_mobilenet"], strict=True):
        axes[0].text(
            val + 0.25,
            bar.get_y() + bar.get_height() / 2.0,
            f"+{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#224B2D",
        )
    axes[0].set_xlim(0.0, float(top_gain["diff_m1_vs_mobilenet"].max()) + 2.4)
    axes[0].set_title("Top-8 Classes: EfficientViM-M1 Gain over MobileNetV3 (3 Seeds)")
    axes[0].set_xlabel("Accuracy Gain (percentage points) ↑")
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.4)

    worst_gap = comp.nsmallest(8, "diff_m1_vs_resnet").sort_values(
        "diff_m1_vs_resnet", ascending=False
    )
    bars_r = axes[1].barh(
        worst_gap["class_name"],
        worst_gap["diff_m1_vs_resnet"],
        color="#C44E52",
        alpha=0.85,
    )
    for bar, val in zip(bars_r, worst_gap["diff_m1_vs_resnet"], strict=True):
        axes[1].text(
            val - 0.3,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="right",
            fontsize=8.2,
            color="#6E1E21",
        )
    axes[1].set_xlim(float(worst_gap["diff_m1_vs_resnet"].min()) - 3.2, 0.0)
    axes[1].set_title("Top-8 Failure Gap: EfficientViM-M1 vs. ResNet-18 (3 Seeds)")
    axes[1].set_xlabel("Accuracy Difference (percentage points)")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_per_class_error_analysis.png", dpi=300)
    plt.close(fig)
    return comp


def _df_to_markdown(df: pd.DataFrame) -> str:
    """将 DataFrame 格式化为标准 Markdown 表格（不依赖 tabulate）。"""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = ["N/A" if pd.isna(row[c]) else str(row[c]) for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    """执行自动汇总与图表生成。"""
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs_df, histories = collect_runs(args.raw_dir, args.seeds)
    if runs_df.empty:
        raise RuntimeError(f"No completed runs found under {args.raw_dir}")

    runs_df.to_csv(args.out_dir / "all_runs_raw.csv", index=False)
    bench_fp32 = _load_benchmark_df(args.bench_dir, precision="fp32")
    summary_df = build_summary_table(runs_df, bench_fp32)
    summary_df.to_csv(args.out_dir / "main_summary_table.csv", index=False)

    # 输出可读 Markdown 汇总表，直接用于论文与 README
    display_cols = [
        "Method",
        "Params (M)",
        "FLOPs@32 (M)",
        "Val Top-1 (%)",
        "Test Top-1 (%)",
        "Test Top-5 (%)",
        "Train Time (min/seed)",
        "BS=1 Latency (ms)",
        "BS=128 Throughput (img/s)",
        "Infer Peak Mem@128 (MB)",
    ]
    md_table = _df_to_markdown(summary_df[display_cols])
    (args.out_dir / "main_summary_table.md").write_text(
        md_table + "\n", encoding="utf-8"
    )
    print(md_table)

    plot_training_curves(histories, args.out_dir)
    plot_pareto_frontier(summary_df, args.out_dir)
    plot_efficiency_curves(bench_fp32, args.out_dir)
    plot_ablation_and_kd(runs_df, args.out_dir)
    analyze_per_class_errors(args.raw_dir, args.seeds, args.out_dir)
    print(f"\nAll tables and 300-DPI figures generated in: {args.out_dir}")


if __name__ == "__main__":
    main()
