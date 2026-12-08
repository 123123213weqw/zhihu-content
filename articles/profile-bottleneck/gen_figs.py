#!/usr/bin/env python3
"""Figures for the profiling article.

fig1_scales.png   three scales: service, step, operator, and what each answers
fig2_budget.png   the five-operator budget, baseline vs optimized
fig3_reorder.png  after the first cut: mHC becomes the new bottom

Numbers from bench/calc_summary.json.
Run:  python3 gen_figs.py  ->  ./images/
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

for _p in ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",):
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)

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
BLUE, RED, GREEN, GRAY, ORANGE, GOLD = "#2288CC", "#BB3333", "#117733", "#777777", "#d97742", "#b8922e"
DARK = "#333333"
C = json.load(open(os.path.join(HERE, "bench", "calc_summary.json")))
ROWS = C["operators"]
TOT = C["totals"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------------------------------------- fig1
def fig1_scales():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 96, "三个尺度:先确认慢,再决定改谁,最后解释为什么慢", ha="center", va="center",
            fontsize=10.4, fontweight="bold", color=DARK)

    bands = [
        (72, 90, "服务级", "tok/s、TTFT、TPOT", "benchmark client、torch profiler"),
        (43, 66, "步级", "每个 kernel 或层的占比、gap", "torch profiler 加 layerwise、nsys"),
        (14, 42, "算子级", "pipe、occupancy、stall、tail", "ncu、event timing"),
    ]
    for y, w, name, what, tool in bands:
        x0 = 50 - w / 2
        ax.add_patch(FancyBboxPatch((x0, y), w, 16, boxstyle="round,pad=1.2,rounding_size=2",
                                    fc="#eef5fb", ec=BLUE, lw=1.0))
        ax.text(x0 + 3, y + 11.6, name, ha="left", va="center", fontsize=9.8, fontweight="bold", color=DARK)
        ax.text(x0 + 3, y + 7.2, what, ha="left", va="center", fontsize=8.4, color="#3f5f78")
        ax.text(x0 + 3, y + 3.0, tool, ha="left", va="center", fontsize=7.6, color=GRAY)

    for y0, y1 in ((70, 61), (41, 32)):
        ax.add_patch(FancyArrowPatch((50, y0), (50, y1), arrowstyle="-|>", mutation_scale=10,
                                     color=GRAY, lw=1.0))
    ax.text(50, 3.2, "反过来的风险:在只占 2.7% 的 kernel 上花一天。", ha="center", va="center",
            fontsize=7.5, color=GRAY)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    save(fig, "fig1_scales.png")


# ---------------------------------------------------------------------------------------------- fig2
def fig2_budget():
    rows = sorted(ROWS, key=lambda r: r["baseline_ms"])
    names = [r["name"] for r in rows]
    y = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    h = 0.34
    ax.barh([i + h / 2 for i in y], [r["baseline_ms"] for r in rows], height=h,
            color="#d9d9d9", edgecolor=GRAY, lw=0.7, label="基线")
    ax.barh([i - h / 2 for i in y], [r["optimized_ms"] for r in rows], height=h,
            color=BLUE, edgecolor="#1b6f9c", lw=0.7, label="优化后")
    for i, r in enumerate(rows):
        ax.text(r["baseline_ms"] + 4, i + h / 2, f'{r["baseline_ms"]:.1f}', va="center", ha="left",
                fontsize=7.8, color="#555555")
        ax.text(r["optimized_ms"] + 4, i - h / 2, f'{r["optimized_ms"]:.1f}', va="center", ha="left",
                fontsize=7.8, color="#1b6f9c")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.6)
    ax.set_xlim(0, 252)
    ax.set_xlabel("毫秒", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("11 层 8K 的算子预算:先改 218 毫秒的那个", fontsize=10.2, pad=8)
    ax.legend(fontsize=7.0, loc="lower right", handlelength=1.2)
    ax.grid(axis="x", color="#f0f0f0", lw=0.7)
    ax.set_axisbelow(True)
    clean(ax)
    ax.text(248, 3.55, f'合计 {TOT["baseline_ms"]:.1f} → {TOT["optimized_ms"]:.1f} ms\n{TOT["speedup"]:.2f}x',
            ha="right", va="center", fontsize=8.0, color=DARK,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", lw=0.6))
    fig.text(0.5, -0.03, "单算子 fixture,11 层稀疏 attention 的合计;只含这五个算子,不是 e2e。",
             ha="center", fontsize=6.6, color=GRAY)
    fig.subplots_adjust(left=0.22, right=0.985, top=0.90, bottom=0.18)
    save(fig, "fig2_budget.png")


# ---------------------------------------------------------------------------------------------- fig3
def fig3_reorder():
    rows = sorted(ROWS, key=lambda r: r["baseline_ms"])
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    for i, r in enumerate(rows):
        b, o = r["baseline_ms"], r["optimized_ms"]
        ax.plot([o, b], [i, i], color="#cccccc", lw=2.0, zorder=1, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch((b, i), (o, i), arrowstyle="-|>", mutation_scale=9,
                                     color=BLUE, lw=1.3, shrinkA=0, shrinkB=0, zorder=2))
        ax.scatter([b], [i], s=42, color=GRAY, zorder=3)
        ax.scatter([o], [i], s=42, color=BLUE, zorder=3)
        ax.text(b + 5, i + 0.17, f"{b:.1f}", fontsize=7.2, color="#555555", va="bottom", ha="left")
        ax.text(o + 5, i - 0.20, f"{o:.1f}", fontsize=7.2, color="#1b6f9c", va="top", ha="left")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["name"] for r in rows], fontsize=8.0)
    ax.set_xlim(0, 255)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("毫秒", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("改完不是结束:第一块砍掉后,mHC 变成新的 bottom", fontsize=10.2, pad=8)
    ax.annotate("新的 bottom:76.0 ms", xy=(77, 3.03), xytext=(105, 3.65), fontsize=7.2, color=RED,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.9))
    ax.grid(axis="x", color="#f0f0f0", lw=0.7)
    ax.set_axisbelow(True)
    clean(ax)
    fig.text(0.5, -0.03, "箭头是省下的毫秒;排序按基线耗时。改完的占比:mHC 43.3%,Masked MHA 32.7%。",
             ha="center", fontsize=6.6, color=GRAY)
    fig.subplots_adjust(left=0.22, right=0.985, top=0.90, bottom=0.18)
    save(fig, "fig3_reorder.png")


# ---------------------------------------------------------------------------------------------- fig4
def fig4_concepts():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.35]})

    # left: tile
    ax = axes[0]
    ax.set_xlim(0, 5.0)
    ax.set_ylim(-1.15, 4.3)
    ax.axis("off")
    ax.set_title("tile:一次处理的数据块", fontsize=10.4, pad=6)
    for i in range(4):
        for j in range(4):
            hot = (i, j) == (1, 1)
            ax.add_patch(Rectangle((j, 3 - i), 1, 1, fc="#dcebf7" if hot else "white",
                                   ec=BLUE if hot else "#bbbbbb", lw=1.0 if hot else 0.7))
    ax.text(2.0, -0.32, "KV token", ha="center", va="center", fontsize=7.8, color=GRAY)
    ax.text(-0.2, 2.0, "query 行", ha="center", va="center", rotation=90, fontsize=7.8, color=GRAY)
    ax.text(2.0, -0.92, "蓝块:128 行 query x 64 token", ha="center", va="center",
            fontsize=7.9, color=DARK)

    # right: wave and tail
    ax = axes[1]
    ax.set_xlim(0, 4.55)
    ax.set_ylim(-1.15, 4.3)
    ax.axis("off")
    ax.set_title("wave 与 tail:最后一批装不满", fontsize=10.4, pad=6)
    for lane in range(4):
        y = 3 - lane - 0.25
        ax.text(-0.08, y + 0.25, f"SM {lane}", ha="right", va="center", fontsize=8.2, color=GRAY)
        for w in range(3):
            ax.add_patch(Rectangle((0.15 + w * 1.05, y), 0.9, 0.5, fc="#dcebf7", ec=BLUE, lw=0.7))
    for lane in range(2):
        ax.add_patch(Rectangle((3.3, 3 - lane - 0.25), 0.9, 0.5, fc="#dcebf7", ec=BLUE, lw=0.7))
    for lane in range(2, 4):
        ax.add_patch(Rectangle((3.3, 3 - lane - 0.25), 0.9, 0.5, fc="#f7dddd", ec=RED, lw=0.7, hatch="//"))
    for w, label in enumerate(("wave 1", "wave 2", "wave 3", "wave 4")):
        ax.text(0.6 + w * 1.05, 4.02, label, ha="center", va="center", fontsize=7.7, color=GRAY)
    ax.annotate("tail:2 个 SM 空转", xy=(3.75, 0.0), xytext=(3.72, -0.82), ha="center", va="center",
                fontsize=7.9, color=RED, arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.8))

    fig.text(0.5, -0.04, "tile 是 program 一次处理的数据块;wave 是同时装进所有 SM 的一批 CTA,最后一批装不满就是 tail。",
             ha="center", fontsize=7.1, color=GRAY)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.88, bottom=0.15, wspace=0.12)
    save(fig, "fig4_concepts.png")


if __name__ == "__main__":
    fig1_scales()
    fig2_budget()
    fig3_reorder()
    fig4_concepts()
