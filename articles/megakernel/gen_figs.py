#!/usr/bin/env python3
"""Figures for the megakernel article.

fig1_timeline.png  multi-kernel timeline vs one persistent kernel (schematic, not to scale)
fig2_speedup.png   DeepSeek Mega MoE speedup vs batch, EP8, two models
fig3_headroom.png  measured interconnect bandwidth as a fraction of what hides the communication

Numbers from bench/calc_summary.json.
Run:  python3 gen_figs.py  ->  ./images/
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Noto Serif CJK JP", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.linewidth": 0.8,
    "axes.titlesize": 10,
    "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})
BLUE, RED, GREEN, GRAY, ORANGE, GOLD = "#2288CC", "#BB3333", "#117733", "#666666", "#d97742", "#b8922e"
PURP, DARK = "#995588", "#333333"
C = json.load(open(os.path.join(HERE, "bench", "calc_summary.json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------------------------------------- fig1
def fig1_timeline():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 97, "一次 decode:一串 kernel,和一个 megakernel", ha="center", va="center", fontsize=9.8,
            fontweight="bold", color=DARK)

    # 上: 多 kernel
    ax.text(2, 84, "分开发射", ha="left", va="center", fontsize=7.6, color=DARK, fontweight="bold")
    x = 12
    for i, (w, name) in enumerate([(9, "RMSNorm"), (14, "QKV"), (7, "RoPE"), (12, "Attn"), (9, "O"), (14, "MLP"), (7, "Add")]):
        ax.add_patch(Rectangle((x, 76), w, 9, fc="#dcebf7", ec=BLUE, lw=0.8))
        ax.text(x + w / 2, 80.5, name, ha="center", va="center", fontsize=5.8, color=DARK)
        ax.add_patch(Rectangle((x + w, 76), 2.2, 9, fc="#e8e8e8", ec="none"))
        ax.text(x + w + 1.1, 72.6, "2.1", ha="center", va="top", fontsize=5.2, color=GRAY)
        # 尾部空闲
        ax.add_patch(Rectangle((x + w * 0.72, 76), w * 0.28, 9, fc="white", ec="none", hatch="////", alpha=0.9))
        x += w + 2.2
    ax.text(x + 1, 80.5, "…", fontsize=9, color=GRAY, va="center")
    ax.text(2, 65.5, "灰色是发射间隔,2.1 微秒一次;斜纹是最后一批线程块跑完、其余 SM 空转的尾巴。",
            ha="left", va="center", fontsize=6.6, color=GRAY)

    # 下: megakernel
    ax.text(2, 47, "一个 kernel", ha="left", va="center", fontsize=7.6, color=DARK, fontweight="bold")
    # 图例用带颜色的文字, 放在绿框内右上的空白处
    ax.text(78.0, 55.0, "绿色:计算", ha="left", va="center", fontsize=6.4, color="#14521f")
    ax.text(88.0, 55.0, "橙色:通信", ha="left", va="center", fontsize=6.4, color="#8a3d18")
    ax.add_patch(FancyBboxPatch((12, 26), 84, 34, boxstyle="round,pad=0.02,rounding_size=1.2", fc="#d9efd9", ec=GREEN, lw=1.1))
    # 计算泳道与通信泳道
    ax.add_patch(Rectangle((13.2, 41.5), 81.6, 8, fc="#b7ddb7", ec="none"))
    ax.add_patch(Rectangle((13.2, 30.5), 81.6, 8, fc="#f7e3d3", ec="none"))
    ax.text(13.2, 51.6, "计算(GEMM, SwiGLU)", ha="left", va="bottom", fontsize=6.4, color="#14521f")
    # 计算分块
    for i in range(6):
        x0 = 14 + i * 13.3
        ax.add_patch(Rectangle((x0, 42.2), 11.5, 6.6, fc="#7cc47c", ec="white", lw=0.8))
        ax.text(x0 + 5.75, 45.5, f"第 {i + 1} 波", ha="center", va="center", fontsize=5.6, color="white")
        ax.add_patch(Rectangle((x0 + 1.2, 31.2), 11.5, 6.6, fc=ORANGE, ec="white", lw=0.8, alpha=0.85))
    ax.text(13, 22.5, "每个波次算完之前,下一波的数据已经在搬;到齐的波次立刻开算。整段只有一次发射,没有尾部空转。",
            ha="left", va="center", fontsize=6.6, color=GRAY)
    ax.annotate("计数器握手", (57, 38.5), (57, 17.5), fontsize=6.2, color=PURP, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=PURP, lw=0.8))
    fig.text(0.5, 0.02, "示意图,不按比例。发射间隔取 2.1 微秒,来自 Hazy Research 的测量。",
             ha="center", fontsize=6.4, color=GRAY)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.07)
    save(fig, "fig1_timeline.png")


# ---------------------------------------------------------------------------------------------- fig2
def fig2_speedup():
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    styles = {"Flash": (BLUE, "o", "V4-Flash, 256 专家", 0.022, "bottom"),
              "Pro": (GREEN, "s", "V4-Pro, 384 专家", -0.024, "top")}
    for model, (col, mk, label, dy, va) in styles.items():
        rs = C["deepseek"]["rows"][model]
        xs = [r["batch"] for r in rs]
        ys = [r["speedup"] for r in rs]
        ax.plot(xs, ys, marker=mk, ms=5, lw=1.5, color=col, label=label)
        for x, y in zip(xs, ys):
            ax.text(x, y + dy, f"{y:.2f}", ha="center", va=va, fontsize=6.8, color=col)
    ax.axhline(1.0, color="#bbbbbb", lw=0.8, ls=(0, (4, 3)))
    ax.text(1.1, 1.012, "不融合", fontsize=6.2, color=GRAY, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 45000)
    ax.set_ylim(0.98, 2.08)
    ax.set_xlabel("每个 rank 的 token 数 (对数轴)", fontsize=8.2)
    ax.set_ylabel("相对不融合的加速比", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("DeepSeek Mega MoE,EP8:小 batch 吃到 1.96 倍,大 batch 稳在 1.5 倍", fontsize=9.4, pad=8)
    ax.legend(fontsize=7.2, loc="lower right", handlelength=1.6)
    ax.grid(axis="y", color="#eeeeee", lw=0.7)
    clean(ax)
    fig.text(0.5, -0.02, "数据: DeepGEMM PR #316,8 个 rank 平均。batch 是每个 rank 上送进 MoE 的 token 数。",
             ha="center", fontsize=6.4, color=GRAY)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.89, bottom=0.21)
    save(fig, "fig2_speedup.png")


# ---------------------------------------------------------------------------------------------- fig3
def fig3_headroom():
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    labels, vals, cols = [], [], []
    for model, col in (("Flash", BLUE), ("Pro", GREEN)):
        for r in C["deepseek"]["rows"][model]:
            if r["batch"] == 1:
                continue
            labels.append(f"{model}\nB={r['batch']}")
            vals.append(r["bw_headroom"])
            cols.append(col)
    xs = range(len(vals))
    ax.bar(xs, vals, width=0.62, color=cols, alpha=0.9)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.35, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, color=DARK)
    ax.axhline(100, color=RED, lw=1.0, ls=(0, (5, 3)))
    ax.set_xlim(-0.7, len(vals) + 0.4)
    ax.text(len(vals) + 0.3, 100.3, "刚好盖住\n通信所需", ha="right", va="bottom", fontsize=6.6, color=RED, linespacing=1.35)
    ax.set_xticks(list(xs), labels, fontsize=6.6)
    ax.set_ylim(90, 110)
    ax.set_ylabel("实测互连带宽 ÷ 所需 (%)", fontsize=8.0)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_title("实测互连带宽刚好压过门槛:通信被计算盖住", fontsize=9.4, pad=8)
    clean(ax)
    fig.text(0.5, -0.03, "所需带宽 = 实测算力 ÷ (2d),d 是中间维;Flash 门槛 4096 FLOP/byte,Pro 6144。B=1 时互连只有 1 GB/s,是四舍五入,不画。",
             ha="center", fontsize=6.3, color=GRAY)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.89, bottom=0.26)
    save(fig, "fig3_headroom.png")




# ---------------------------------------------------------------------------------------------- fig4
def fig4_attribution():
    h = C["hbm_roundtrip"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})
    parts = [("发射", h["launch_saved_us"], GRAY), ("显存往返", h["total_us"], ORANGE),
             ("重叠", h["overlap_residual_us"], GREEN)]
    bottom = 0
    xs = [0]
    for name, v, col in parts:
        a.bar(xs, v, bottom=bottom, width=0.5, color=col)
        a.text(0.34, bottom + v / 2, f"{name} {v:.1f}", va="center", ha="left", fontsize=7.2, color=DARK)
        bottom += v
    a.bar([0.62], [h["saved_us"]], width=0.22, color="#c9c9c9")
    a.text(0.62, h["saved_us"] + 2, f"{h['saved_us']:.1f} µs", ha="center", va="bottom", fontsize=7.2, color=DARK)
    a.text(0.62, -6, "合计", ha="center", va="top", fontsize=6.8, color=GRAY)
    a.set_xlim(-0.5, 0.85)
    a.set_ylim(0, 122)
    a.set_xticks([])
    a.set_ylabel("省下的时间 (µs)", fontsize=8.0)
    a.tick_params(axis="y", labelsize=7.0)
    a.set_title("Flash, batch 512:省下的 106.9 微秒怎么分", fontsize=8.8, pad=6)
    a.grid(axis="y", color="#eeeeee", lw=0.7)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

    for model, col, mk in (("Flash", BLUE, "o"), ("Pro", GREEN, "s")):
        rs = C["deepseek"]["rows"][model]
        xs2 = [r["batch"] for r in rs]
        ys2 = [r["saved_fraction_pct"] for r in rs]
        b.plot(xs2, ys2, marker=mk, ms=5, lw=1.5, color=col, label=f"V4-{model}")
        for x, y in zip(xs2, ys2):
            if x == 1:
                b.text(x * 1.25, y + 0.6, f"{y:.0f}%", ha="left", va="bottom", fontsize=6.6, color=col)
            else:
                b.text(x, y + 0.8, f"{y:.0f}%", ha="center", va="bottom", fontsize=6.6, color=col)
    b.set_xscale("log")
    b.set_xlim(0.7, 60000)
    b.set_ylim(30, 54)
    b.set_xlabel("每个 rank 的 token 数 (对数轴)", fontsize=8.0)
    b.set_ylabel("融合抹掉的时间占比 (%)", fontsize=8.0)
    b.tick_params(labelsize=7.0)
    b.set_title("这条曲线随 batch 变平, 就是固定开销被摊薄", fontsize=8.8, pad=6)
    b.legend(fontsize=6.8, loc="upper right", handlelength=1.4)
    b.grid(axis="y", color="#eeeeee", lw=0.7)
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    fig.text(0.5, -0.03, "左图三项是推算: 发射按 4 次 x 2.1 微秒, 显存按 4 个边界 x 2S/β, 其余归于重叠。右图等于 1 减加速比的倒数。",
             ha="center", fontsize=6.3, color=GRAY)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig4_attribution.png")


if __name__ == "__main__":
    fig1_timeline()
    fig2_speedup()
    fig3_headroom()
    fig4_attribution()
