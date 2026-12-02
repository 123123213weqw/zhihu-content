#!/usr/bin/env python3
"""Figures for the agentic scheduling article.

fig1_contend.png  prefill CTAs take the SMs, decode waits (schematic)
fig2_boundary.png decode arithmetic intensity vs batch, three context lengths, two machines
fig3_chunk.png    chunk size: TTFT falls, TPOT rises, and where the SLO cuts

Numbers from bench/calc_summary.json.
Run:  python3 gen_figs.py  ->  ./images/
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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
S = json.load(open(os.path.join(HERE, "bench", "sched.json")))
N = S["model"]["params"]
K = S["model"]["kv_bytes_per_token"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------------------------------------- fig1
def fig1_contend():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 96, "同一个 SM 上:prefill 的块没退,decode 的块上不来", ha="center", va="center", fontsize=9.6,
            fontweight="bold", color=DARK)

    # 三行: 只有 decode, 只有 prefill, 混在一起
    rows = [(72, "只有 decode"), (44, "只有 prefill"), (14, "混在一起")]
    for y, name in rows:
        ax.text(1, y + 7, name, ha="left", va="center", fontsize=7.2, color=DARK, fontweight="bold")
    # decode only: 每 10ms 一步
    for i in range(5):
        ax.add_patch(Rectangle((14 + i * 16, 72), 9, 11, fc="#b7ddb7", ec=GREEN, lw=0.8))
        ax.text(18.5 + i * 16, 77.5, "10", ha="center", va="center", fontsize=5.8, color="#14521f")
    # prefill only: 一根长条
    ax.add_patch(Rectangle((14, 44), 76, 11, fc="#dcebf7", ec=BLUE, lw=0.8))
    ax.text(52, 49.5, "一个长 prefill,50 毫秒", ha="center", va="center", fontsize=6.6, color=DARK)
    # mixed: prefill 占着, decode 被推迟
    ax.add_patch(Rectangle((14, 14), 76, 11, fc="#dcebf7", ec=BLUE, lw=0.8))
    ax.text(52, 19.5, "prefill 的块一直占着 SM", ha="center", va="center", fontsize=6.6, color=DARK)
    ax.add_patch(Rectangle((14, 4.5), 9, 6, fc="#b7ddb7", ec=GREEN, lw=0.8))
    ax.add_patch(Rectangle((55, 4.5), 9, 6, fc="#b7ddb7", ec=GREEN, lw=0.8))
    ax.add_patch(Rectangle((71, 4.5), 9, 6, fc="#b7ddb7", ec=GREEN, lw=0.8))
    ax.annotate("", (55, 8), (23, 8), arrowprops=dict(arrowstyle="<|-", color=RED, lw=1.0, linestyle=(0, (4, 3))))
    ax.text(39, 10.2, "decode 等了 41 毫秒", ha="center", va="bottom", fontsize=6.2, color=RED)
    ax.text(50, 0.2, "示意图。真实系统里 prefill 的块会被切成 chunk,但同一时刻占着 SM 的事实不变。",
            ha="center", va="bottom", fontsize=6.2, color=GRAY)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    save(fig, "fig1_contend.png")


# ---------------------------------------------------------------------------------------------- fig2
def fig2_boundary():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    for ax, hw_name, b_w in ((axes[0], "C500 BF16", 2), (axes[1], "H100 FP8", 1)):
        hw = S["hardware"]["c500" if b_w == 2 else "h100_fp8"]
        rows = [r for r in C["boundary"] if r["hw"] == hw_name]
        ridge = rows[0]["ridge"]
        xs = list(range(1, 1025))
        for r, col in zip(rows, (BLUE, ORANGE, GREEN)):
            ys = [2 * N * b / (N * b_w + b * r["ctx"] * K) for b in xs]
            ax.plot(xs, ys, lw=1.4, color=col, label=f"上下文 {r['ctx'] // 1024}K" if r["ctx"] >= 1024 else f"上下文 {r['ctx']}")
            cap = r["capacity"]
            if cap >= 1:
                ax.plot([cap], [2 * N * cap / (N * b_w + cap * r["ctx"] * K)], marker="o", ms=5, color=col)
                ax.annotate(f"容量 {cap}", (cap, 2 * N * cap / (N * b_w + cap * r["ctx"] * K)),
                            (cap * 1.15, 2 * N * cap / (N * b_w + cap * r["ctx"] * K) * 0.62),
                            fontsize=6.0, color=col)
        ax.axhline(ridge, color=RED, lw=1.0, ls=(0, (5, 3)))
        ax.text(1.1, ridge * 1.08, f"脊线 {ridge:.0f} FLOP/byte", fontsize=6.4, color=RED, va="bottom")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 1200)
        ax.set_ylim(1, 3000)
        ax.set_title(hw_name, fontsize=9.0, pad=6)
        ax.set_xlabel("decode 的 batch (对数轴)", fontsize=7.8)
        ax.tick_params(labelsize=7.0)
        ax.grid(color="#f0f0f0", lw=0.7)
        ax.legend(fontsize=6.4, loc="lower right", handlelength=1.4)
        clean(ax)
    axes[0].set_ylabel("算术强度 (FLOP/byte, 对数轴)", fontsize=7.8)
    fig.suptitle("decode 能不能进算力受限,取决于上下文有多长", fontsize=9.6, y=1.02)
    fig.text(0.5, -0.03, "曲线是 2NB/(N·b_w+B·L·k),圆点是显存放得下的最大 batch。曲线在圆点以下,就永远吃不到算力。",
             ha="center", fontsize=6.3, color=GRAY)
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig2_boundary.png")


# ---------------------------------------------------------------------------------------------- fig3
def fig3_chunk():
    rows = C["chunk"]["rows"]
    xs = [r["chunk"] for r in rows]
    ttft = [r["ttft_ms"] for r in rows]
    tpot = [r["tpot_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.axvspan(50, 250, color="#eef5fb", zorder=0)
    ax.plot(xs, ttft, marker="o", ms=4.5, lw=1.5, color=BLUE, label="TTFT")
    ax.plot(xs, tpot, marker="s", ms=4.5, lw=1.5, color=ORANGE, label="TPOT")
    ax.axhline(15, color=RED, lw=1.0, ls=(0, (5, 3)))
    ax.text(13500, 16.2, "TPOT 的 SLO,15 ms", fontsize=6.6, color=RED, va="bottom", ha="right")
    ax.annotate("chunk 250:TTFT 494 ms", (250, 493.8), (300, 900), fontsize=6.8, color=DARK,
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8))
    ax.annotate("不切:两条线并到 174 ms", (8192, 173.8), (640, 95), fontsize=6.8, color=DARK,
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8))
    ax.text(60, 1700, "TPOT 守得住的区间", fontsize=6.6, color="#3f6b8a", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(50, 14000)
    ax.set_ylim(8, 2600)
    ax.set_xlabel("chunk 大小 (token, 对数轴)", fontsize=8.2)
    ax.set_ylabel("毫秒 (对数轴)", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("chunk 是拿 TPOT 换 TTFT 的旋钮:8192 token 的 prompt", fontsize=9.4, pad=8)
    ax.legend(fontsize=7.0, loc="upper right", handlelength=1.4)
    ax.grid(color="#f0f0f0", lw=0.7)
    clean(ax)
    fig.text(0.5, -0.03, "模型:每 token 的 prefill 20 µs,decode 一步 10 ms。TTFT 按 prompt 总计算加每块一次 decode 步估,TPOT 按一步 decode 加一块 prefill 估。",
             ha="center", fontsize=6.3, color=GRAY)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.20)
    save(fig, "fig3_chunk.png")


if __name__ == "__main__":
    fig1_contend()
    fig2_boundary()
    fig3_chunk()
