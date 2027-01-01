"""生成课程论文方法章节的网络结构图（300 DPI）。

包含三个子图：
(a) 课程规模 EfficientViM-CIFAR-M1 整体流水线与多阶段隐藏状态融合（MSF）；
(b) HSM-SSD 核心模块（压缩 -> 隐藏状态空间混合 -> 空间广播回投）；
(c) H2 等容量卷积消融模块 EquivConvMixer（5.86M vs. 5.94M）。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#EEF3F8",
    edgecolor: str = "#3B5B84",
    title_size: float = 8.4,
    sub_size: float = 7.0,
    lw: float = 1.25,
    title_color: str = "#1A2433",
    sub_color: str = "#3A4A5E",
    rounding: float = 0.08,
    linestyle: str = "-",
) -> tuple[float, float, float, float]:
    """绘制圆角模块框并返回中心坐标及边缘锚点所需尺寸。"""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        linewidth=lw,
        edgecolor=edgecolor,
        facecolor=facecolor,
        linestyle=linestyle,
        zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    cy = y + h / 2.0
    if subtitle:
        ax.text(
            cx,
            cy + h * 0.16,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            cx,
            cy - h * 0.20,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=sub_color,
            linespacing=1.22,
            zorder=4,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.2,
            zorder=4,
        )
    return x, y, w, h


def _arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#34495E",
    lw: float = 1.25,
    ls: str = "-",
    rad: float = 0.0,
    style: str = "-|>",
    mutation_scale: float = 11.0,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=2,
    )
    ax.add_patch(arr)


def build_architecture_figure(output_path: Path) -> None:
    """绘制三面板网络结构图并保存为 300-DPI PNG。"""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(11.2, 5.95), dpi=300, facecolor="white")

    # (a) 课程规模 EfficientViM-CIFAR-M1 整体流程
    ax_a = fig.add_axes([0.02, 0.50, 0.96, 0.47])
    ax_a.set_xlim(0.0, 12.6)
    ax_a.set_ylim(0.0, 3.35)
    ax_a.axis("off")

    # Background container for panel (a)
    ax_a.add_patch(
        FancyBboxPatch(
            (0.08, 0.12),
            12.44,
            3.12,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=0.9,
            edgecolor="#CBD5E1",
            facecolor="#FAFCFF",
            zorder=0,
        )
    )
    ax_a.text(
        0.28,
        2.96,
        "(a) Course-Scale EfficientViM-CIFAR-M1 Pipeline (5.94M, 289.3M FLOPs @ 32×32)",
        fontsize=9.6,
        fontweight="bold",
        color="#111827",
        va="center",
    )

    y_main = 1.54
    h_main = 0.98

    _draw_box(
        ax_a,
        0.30,
        y_main,
        1.22,
        h_main,
        "Input Image",
        "3 × 32 × 32\n(CIFAR-100)",
        facecolor="#F1F5F9",
        edgecolor="#64748B",
    )
    _draw_box(
        ax_a,
        1.86,
        y_main,
        1.48,
        h_main,
        "CifarStem (2×)",
        "3×3 s=1 → s=2 → s=1\nPreserves N < L",
        facecolor="#E0F2FE",
        edgecolor="#0284C7",
    )
    _draw_box(
        ax_a,
        3.68,
        y_main,
        1.64,
        h_main,
        "Stage 1 (×2 Blocks)",
        "128 × 16 × 16\nL=256, N=49",
        facecolor="#FFF4E5",
        edgecolor="#D97706",
    )
    _draw_box(
        ax_a,
        5.66,
        y_main,
        1.64,
        h_main,
        "Stage 2 (×2 Blocks)",
        "192 × 8 × 8\nL=64, N=25",
        facecolor="#FFF4E5",
        edgecolor="#D97706",
    )
    _draw_box(
        ax_a,
        7.64,
        y_main,
        1.64,
        h_main,
        "Stage 3 (×2 Blocks)",
        "320 × 4 × 4\nL=16, N=9",
        facecolor="#FFF4E5",
        edgecolor="#D97706",
    )
    _draw_box(
        ax_a,
        9.62,
        y_main,
        1.30,
        h_main,
        "AvgPool +\nLinear Head",
        "z⁽⁰⁾ ∈ ℝ¹⁰⁰",
        facecolor="#ECFDF5",
        edgecolor="#059669",
        title_size=7.9,
    )
    _draw_box(
        ax_a,
        11.24,
        y_main + 0.08,
        1.06,
        0.86,
        "Logits",
        "100 classes",
        facecolor="#EEF2FF",
        edgecolor="#4F46E5",
    )

    # Main horizontal arrows
    xs = [
        (1.54, 1.84),
        (3.36, 3.66),
        (5.34, 5.64),
        (7.32, 7.62),
        (9.30, 9.60),
        (10.94, 11.22),
    ]
    for x1, x2 in xs:
        _arrow(ax_a, (x1, y_main + h_main / 2), (x2, y_main + h_main / 2))

    # Downsample notes above transitions between stages
    ax_a.text(5.49, 2.71, "2×↓", ha="center", fontsize=6.8, color="#6B7280")
    ax_a.text(7.47, 2.71, "2×↓", ha="center", fontsize=6.8, color="#6B7280")

    # Small block structure note under stages
    ax_a.text(
        6.48,
        1.24,
        "Each Block:  3×3 DWConv  →  LayerNorm + Mixer "
        "(HSM-SSD or ConvEquiv)  →  3×3 DWConv  →  FFN (exp=4)",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#92400E",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#FFFBEB",
            "edgecolor": "#FCD34D",
            "lw": 0.75,
        },
        zorder=5,
    )

    # MSF Box below head
    _draw_box(
        ax_a,
        9.40,
        0.30,
        1.74,
        0.64,
        "MSF Fusion",
        "Σ softmax(β̂⁽ˢ⁾)·z⁽ˢ⁾",
        facecolor="#F5F3FF",
        edgecolor="#7C3AED",
        title_size=8.0,
        sub_size=6.9,
    )

    # Dashed skip arrows from each Stage's hidden state h^(s) to MSF
    stage_cx = [4.50, 6.48, 8.46]
    bus_ys = [0.46, 0.62, 0.78]
    labels = ["h⁽¹⁾ (N=49)", "h⁽²⁾ (N=25)", "h⁽³⁾ (N=9)"]
    for cx, by, lbl in zip(stage_cx, bus_ys, labels, strict=True):
        ax_a.plot(
            [cx, cx, 9.38],
            [y_main - 0.02, by, by],
            linestyle="--",
            color="#7C3AED",
            linewidth=1.1,
            zorder=2,
        )
        _arrow(ax_a, (9.12, by), (9.38, by), color="#7C3AED", lw=1.1, ls="-")
        ax_a.text(
            cx + 0.08,
            by + 0.07,
            lbl,
            fontsize=6.4,
            color="#6D28D9",
            ha="left",
            va="bottom",
        )

    # Arrow from MSF into Final Logits
    _arrow(
        ax_a,
        (11.16, 0.62),
        (11.77, y_main + 0.06),
        color="#7C3AED",
        lw=1.2,
        rad=0.18,
    )
    ax_a.text(
        11.88,
        0.98,
        "aux +\nmain",
        fontsize=6.3,
        color="#6D28D9",
        ha="center",
        va="center",
    )

    # Note on Mini config
    ax_a.text(
        0.30,
        0.36,
        "Mini Variant (2.24M):  Channels [64, 128, 192],  "
        "States N = [32, 16, 8],  Depths [2, 2, 2]",
        fontsize=6.8,
        color="#475569",
        va="center",
        style="italic",
    )

    # (b) HSM-SSD 核心模块
    ax_b = fig.add_axes([0.02, 0.04, 0.57, 0.43])
    ax_b.set_xlim(0.0, 8.3)
    ax_b.set_ylim(0.0, 3.05)
    ax_b.axis("off")

    ax_b.add_patch(
        FancyBboxPatch(
            (0.08, 0.08),
            8.14,
            2.88,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=0.9,
            edgecolor="#CBD5E1",
            facecolor="#FFFCF8",
            zorder=0,
        )
    )
    ax_b.text(
        0.26,
        2.68,
        "(b) HSM-SSD Core Module   [Total: O(ND² + LND),  N ≪ L]",
        fontsize=9.4,
        fontweight="bold",
        color="#9A3412",
        va="center",
    )

    # Row 1 (top branch): Parameter generation
    _draw_box(
        ax_b,
        0.26,
        1.10,
        1.06,
        0.86,
        "x_in",
        "(L × D)\nafter LN",
        facecolor="#F1F5F9",
        edgecolor="#64748B",
        title_size=8.2,
    )
    _draw_box(
        ax_b,
        1.64,
        1.78,
        2.06,
        0.64,
        "1×1 Linear + 3×3 DWConv",
        "B̂, C, Δ ∈ ℝᴸˣᴺ",
        facecolor="#FEF3C7",
        edgecolor="#D97706",
        title_size=7.3,
        sub_size=6.8,
    )
    _draw_box(
        ax_b,
        4.04,
        1.78,
        2.12,
        0.64,
        "Single-Head Importance",
        "A = softmax(Δ + â) ∈ ℝᴸˣᴺ",
        facecolor="#FDE68A",
        edgecolor="#B45309",
        title_size=7.3,
        sub_size=6.8,
    )

    # Row 2 (main HSM flow)
    _draw_box(
        ax_b,
        1.64,
        0.56,
        1.58,
        0.88,
        "Compress",
        "h_in = (A⊙B̂)ᵀ x_in\n(N × D)  [O(LND)]",
        facecolor="#FFEDD5",
        edgecolor="#EA580C",
        title_size=8.0,
        sub_size=6.5,
    )
    _draw_box(
        ax_b,
        3.56,
        0.50,
        2.14,
        1.00,
        "HSM in ℝᴺˣᴰ",
        "h, z = Linear(h_in)\nLinear(h⊙SiLU(z) + D_skip·h)\n[O(ND²)]",
        facecolor="#FED7AA",
        edgecolor="#C2410C",
        title_size=8.0,
        sub_size=6.2,
    )
    _draw_box(
        ax_b,
        6.04,
        0.56,
        1.20,
        0.88,
        "Broadcast",
        "x_out = C h_out\n[O(LND)]",
        facecolor="#FFEDD5",
        edgecolor="#EA580C",
        title_size=7.8,
        sub_size=6.5,
    )
    _draw_box(
        ax_b,
        7.46,
        0.66,
        0.60,
        0.68,
        "x_out",
        "L×D",
        facecolor="#F1F5F9",
        edgecolor="#64748B",
        title_size=7.2,
        sub_size=6.2,
    )

    # Arrows inside (b)
    _arrow(ax_b, (1.34, 1.72), (1.62, 2.08), color="#B45309", lw=1.1)
    _arrow(ax_b, (3.72, 2.10), (4.02, 2.10), color="#B45309", lw=1.1)
    _arrow(ax_b, (1.34, 1.32), (1.62, 1.00), color="#C2410C", lw=1.2)
    _arrow(ax_b, (3.24, 1.00), (3.54, 1.00), color="#C2410C", lw=1.2)
    _arrow(ax_b, (5.72, 1.00), (6.02, 1.00), color="#C2410C", lw=1.2)
    _arrow(ax_b, (7.26, 1.00), (7.44, 1.00), color="#34495E", lw=1.2)

    # A, B̂ feeding Compress; C feeding Broadcast (well separated labels)
    ax_b.plot(
        [4.60, 4.60, 2.43, 2.43],
        [1.76, 1.66, 1.66, 1.46],
        color="#B45309",
        lw=1.0,
        ls="--",
        zorder=2,
    )
    _arrow(ax_b, (2.43, 1.60), (2.43, 1.46), color="#B45309", lw=1.0)
    ax_b.text(
        2.78,
        1.685,
        "A, B̂",
        fontsize=6.3,
        color="#92400E",
        ha="center",
        va="bottom",
        bbox={
            "boxstyle": "square,pad=0.05",
            "facecolor": "#FFFCF8",
            "edgecolor": "none",
        },
        zorder=5,
    )

    ax_b.plot(
        [3.38, 3.38, 6.64, 6.64],
        [1.76, 1.54, 1.54, 1.46],
        color="#0369A1",
        lw=1.0,
        ls="--",
        zorder=1,
    )
    _arrow(ax_b, (6.64, 1.58), (6.64, 1.46), color="#0369A1", lw=1.0)
    ax_b.text(
        5.82,
        1.57,
        "C",
        fontsize=6.6,
        color="#0369A1",
        ha="center",
        va="bottom",
        bbox={
            "boxstyle": "square,pad=0.05",
            "facecolor": "#FFFCF8",
            "edgecolor": "none",
        },
        zorder=5,
    )

    # Output hidden state h_out to MSF
    _arrow(
        ax_b,
        (4.63, 0.48),
        (4.63, 0.22),
        color="#7C3AED",
        lw=1.1,
        ls="--",
    )
    ax_b.text(
        4.75,
        0.28,
        "h_out → MSF (at Stage end)",
        fontsize=6.5,
        color="#6D28D9",
        va="center",
    )

    # (c) 等容量卷积消融模块 EquivConvMixer
    ax_c = fig.add_axes([0.60, 0.04, 0.38, 0.43])
    ax_c.set_xlim(0.0, 5.5)
    ax_c.set_ylim(0.0, 3.05)
    ax_c.axis("off")

    ax_c.add_patch(
        FancyBboxPatch(
            (0.08, 0.08),
            5.34,
            2.88,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=0.9,
            edgecolor="#CBD5E1",
            facecolor="#FAF8F5",
            zorder=0,
        )
    )
    ax_c.text(
        0.26,
        2.68,
        "(c) H2 Ablation: EquivConvMixer",
        fontsize=9.4,
        fontweight="bold",
        color="#5C4033",
        va="center",
    )
    ax_c.text(
        0.26,
        2.36,
        "Equal-capacity control: 5.86M vs. 5.94M (Δ = 1.3%)",
        fontsize=7.1,
        color="#786155",
        va="center",
        style="italic",
    )

    _draw_box(
        ax_c,
        0.28,
        1.10,
        0.84,
        0.86,
        "x_in",
        "H×W×D",
        facecolor="#F1F5F9",
        edgecolor="#64748B",
        title_size=7.8,
        sub_size=6.5,
    )
    _draw_box(
        ax_c,
        1.34,
        1.10,
        1.12,
        0.86,
        "3×3 DWConv",
        "Local spatial\nmixing only",
        facecolor="#EFEBE9",
        edgecolor="#795548",
        title_size=7.2,
        sub_size=6.2,
    )
    _draw_box(
        ax_c,
        2.68,
        1.04,
        1.42,
        0.98,
        "1×1 Conv (D→2D)",
        "+ SiLU Gate\n(u⊙SiLU(z)+D_skip·u)",
        facecolor="#E7D8CE",
        edgecolor="#6D4C41",
        title_size=7.0,
        sub_size=5.9,
    )
    _draw_box(
        ax_c,
        4.32,
        1.10,
        0.92,
        0.86,
        "1×1 Conv",
        "(D→D)\nx_out",
        facecolor="#EFEBE9",
        edgecolor="#795548",
        title_size=7.2,
        sub_size=6.3,
    )

    _arrow(ax_c, (1.14, 1.53), (1.32, 1.53), color="#5C4033", lw=1.2)
    _arrow(ax_c, (2.48, 1.53), (2.66, 1.53), color="#5C4033", lw=1.2)
    _arrow(ax_c, (4.12, 1.53), (4.30, 1.53), color="#5C4033", lw=1.2)

    ax_c.text(
        2.75,
        0.48,
        "Replaces ONLY global hidden-state mixing (HSM-SSD)\n"
        "with local 3×3 convolution; matches projection &\n"
        "gating capacity (~3D² params) to isolate mechanism.",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#4E342E",
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#F5EFEA",
            "edgecolor": "#D7CCC8",
            "lw": 0.75,
        },
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    size_kb = output_path.stat().st_size / 1024
    print(f"Generated architecture figure: {output_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    build_architecture_figure(Path("results/summary/fig0_architecture.png"))
