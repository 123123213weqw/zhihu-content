#!/usr/bin/env python3
"""Figures for the MetaX tensor-unit article.

fig1_units.png     one wavefront, three kinds of work: scalar / vector / tensor, and the register class each one reads
fig2_regs.png      the register wall: waves resident per AP vs registers per thread, and one PEU's 32768 registers
fig3_instr.png     what 64 threads hold for one 16x16x16 INT8 instruction, and the three 16x16 matrices they make up
fig4_ladder.png    multiply-adds per clock per AP for the five compute paths

All numbers come from bench/calc_summary.json.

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
S = json.load(open(os.path.join(HERE, "bench", "calc_summary.json"), encoding="utf-8"))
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
BLUE, RED, GREEN, GRAY, ORANGE, GOLD, PURPLE = "#2288CC", "#BB3333", "#117733", "#777777", "#d97742", "#b8922e", "#7b5ea7"
DARK = "#333333"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, fc="#eef5fb", ec=BLUE, lw=1.0, pad=0.5, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={pad}",
                                fc=fc, ec=ec, lw=lw, linestyle=ls))


def arrow(ax, x1, y1, x2, y2, color=GRAY, lw=1.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                 color=color, lw=lw, linestyle=ls, shrinkA=1, shrinkB=1))


# ---------------------------------------------------------------------------------------------- fig1
def fig1_units():
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 97, "一条波前里的三种活,分给三个单元", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=DARK)

    box(ax, 18, 84, 64, 9, fc="#f4f4f4", ec=GRAY)
    ax.text(50, 88.5, "一条波前:64 个线程的指令流,按顺序发出去", ha="center", va="center", fontsize=8.2, color=DARK)

    cols = [
        ("标量单元", BLUE, "整条波前做一次", "下标,地址,循环边界,分支", "streg:整条波前一份",
         "llvm.mxc.block.id.x", "#eef5fb"),
        ("矢量单元", GREEN, "64 个线程各做一次", "加减乘除,指数,量化缩放", "mtreg:每个线程各一份",
         "llvm.fma.f32", "#eef7ef"),
        ("张量单元", RED, "64 个线程合做一次", "一块 16 × 16 的矩阵乘加", "mtreg:每线程 4 + 4 + 4 个",
         "llvm.mxc.mma.f32.16x16x2bf16", "#fbeeee"),
    ]
    xs = [3, 35.5, 68]
    for (name, color, who, what, reg, ir, fc), x in zip(cols, xs):
        arrow(ax, x + 14.5, 84, x + 14.5, 76.5, color=color, lw=1.2)
        box(ax, x, 24, 29, 52, fc=fc, ec=color, lw=1.2)
        ax.add_patch(Rectangle((x, 69), 29, 7, fc=color, ec="none"))
        ax.text(x + 14.5, 72.5, name, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        ax.text(x + 14.5, 61.5, who, ha="center", va="center", fontsize=8.4, color=DARK)
        ax.text(x + 14.5, 51, what, ha="center", va="center", fontsize=7.4, color="#3f5f78")
        ax.plot([x + 4, x + 25], [43.5, 43.5], color=color, lw=0.7)
        ax.text(x + 14.5, 36.5, reg, ha="center", va="center", fontsize=7.2, color=DARK)
        ax.text(x + 14.5, 28.5, ir, ha="center", va="center", fontsize=5.6, family="monospace", color=GRAY)
    ax.text(50, 16, "编译器把三类活分别降成每个框最下面的那行 IR 指令", ha="center", va="center", fontsize=6.6, color=GRAY)
    ax.text(50, 10.5, "哪些走标量单元,IR 里看不出来,是驱动加载时的后端决定的", ha="center", va="center",
            fontsize=6.6, color=GRAY)
    ax.text(50, 4.5, "名字按招股书的叫法:标量,矢量,张量三类运算单元", ha="center", va="center", fontsize=6.6, color=GRAY)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, "fig1_units.png")


# ---------------------------------------------------------------------------------------------- fig2
def fig2_regs():
    occ = S["occupancy"]["by_regs"]
    regs = sorted(int(k) for k in occ)
    waves = [occ[str(r)]["waves"] for r in regs]
    rf = S["register_file"]["regs_per_peu_if_split_evenly"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})

    xs, ys = [], []
    for i, r in enumerate(regs):
        xs += [r, regs[i + 1] if i + 1 < len(regs) else r * 2]
        ys += [waves[i], waves[i]]
    a1.step(xs, ys, where="post", color=BLUE, lw=1.6)
    a1.axhline(32, color=GRAY, lw=0.8, ls=(0, (4, 3)))
    a1.text(2300, 34.2, "上限 32 条波前 (2048 个线程)", fontsize=6.8, color=GRAY, va="bottom", ha="right")
    for r, txt, tx, ty in ((64, "64 个:占满 32 条", 88, 26.0), (128, "128 个:剩 16 条", 175, 19.5),
                           (256, "256 个:剩 8 条", 350, 11.5)):
        w = occ[str(r)]["waves"]
        a1.plot([r], [w], marker="o", ms=5, color=RED, zorder=5)
        a1.annotate(txt, (r, w), (tx, ty), fontsize=7.0, color=DARK,
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7))
    a1.set_xscale("log", base=2)
    a1.set_xticks(regs)
    a1.set_xticklabels([str(r) for r in regs], fontsize=7)
    a1.set_xlim(14, 2300)
    a1.set_ylim(0, 37)
    a1.set_xlabel("每个线程用的寄存器数 (mtreg)", fontsize=8.0)
    a1.set_ylabel("每个 AP 能同时放下的波前数", fontsize=8.0)
    a1.set_title("寄存器越多,能同时跑的波前越少", fontsize=9.4, pad=6)
    a1.grid(color="#f0f0f0", lw=0.7)

    # right: one PEU's registers filled by four wavefronts of 128 registers, the budget in the mcoplib comment
    a2.set_xlim(0, 100)
    a2.set_ylim(0, 100)
    a2.axis("off")
    a2.text(50, 95, "一个 PEU 的 32768 个寄存器", ha="center", va="center", fontsize=9.0, fontweight="bold", color=DARK)
    shades = ["#cfe3f3", "#a9cbe8", "#7fb1dc", "#4f93cc"]
    for i in range(4):
        y0 = 22 + i * 17
        a2.add_patch(Rectangle((8, y0), 84, 15, fc=shades[i], ec="white", lw=1.2))
        a2.text(50, y0 + 7.5, f"波前 {i + 1}:64 个线程 × 128 个 = 8192", ha="center", va="center", fontsize=7.2, color=DARK)
    a2.text(50, 13.5, "沐曦算子库的注释:4 条波前要落在一个 PEU 上,每线程寄存器少于 128",
            ha="center", va="center", fontsize=6.2, color=GRAY)
    a2.text(50, 7.0, "4 × 8192 = 32768,正好用完", ha="center", va="center", fontsize=6.2, color=GRAY)
    a2.text(50, 0.5, "共享内存 4 × 16 KB = 64 KB,也正好用完", ha="center", va="center", fontsize=6.2, color=GRAY)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.16, wspace=0.22)
    save(fig, "fig2_regs.png")


# ---------------------------------------------------------------------------------------------- fig3
def fig3_instr():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 100)
    ax.axis("off")
    ax.text(50, 96, "一条 16 × 16 × 16 的 INT8 指令:64 个线程各拿什么", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=DARK)

    # left: one thread's registers
    ax.text(15, 86, "一个线程", ha="center", va="center", fontsize=8.2, color=DARK)
    rows = [("A:4 个 INT8", "4 字节,1 个寄存器", BLUE, "#eef5fb"),
            ("B:4 个 INT8", "4 字节,1 个寄存器", GREEN, "#eef7ef"),
            ("C:4 个 INT32", "16 字节,4 个寄存器", RED, "#fbeeee")]
    for i, (t1, t2, color, fc) in enumerate(rows):
        y0 = 68 - i * 18
        box(ax, 2, y0, 26, 13, fc=fc, ec=color, lw=1.0)
        ax.text(15, y0 + 8.3, t1, ha="center", va="center", fontsize=7.8, color=DARK)
        ax.text(15, y0 + 3.8, t2, ha="center", va="center", fontsize=6.6, color="#3f5f78")
    ax.text(15, 13, "64 个线程一样多", ha="center", va="center", fontsize=7.0, color=GRAY)
    ax.text(15, 6.5, "64 x (4 + 4 + 4)", ha="center", va="center", fontsize=6.6, family="monospace", color=GRAY)

    # right: the three 16x16 matrices they add up to
    grids = [("A", 256, "16 × 16 个 INT8", BLUE, "#eef5fb"), ("B", 256, "16 × 16 个 INT8", GREEN, "#eef7ef"),
             ("C", 256, "16 × 16 个 INT32", RED, "#fbeeee")]
    gx = [37, 57.5, 78]
    for (name, n, lab, color, fc), x in zip(grids, gx):
        for r in range(16):
            for c in range(16):
                ax.add_patch(Rectangle((x + c * 1.1, 27 + r * 2.6), 1.0, 2.4, fc=fc, ec=color, lw=0.25))
        ax.text(x + 8.8, 88, name, ha="center", va="center", fontsize=9.6, fontweight="bold", color=color)
        ax.text(x + 8.8, 20, lab, ha="center", va="center", fontsize=7.2, color=DARK)
        ax.text(x + 8.8, 13.5, f"64 x 4 = {n}", ha="center", va="center", fontsize=7.0, family="monospace", color=GRAY)
    arrow(ax, 29.5, 50, 35.5, 50, color=GRAY)
    ax.text(50, 4.5, "新的 C 等于旧的 C 加上 A 乘 B,一条指令 4096 次乘加,每个线程 64 次",
            ha="center", va="center", fontsize=7.0, color=DARK)
    ax.text(50, -1.5, "每个线程的 4 个数落在矩阵的哪一格,INT8 版没有单独探过,图里不画对应关系",
            ha="center", va="center", fontsize=6.2, color=GRAY)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, "fig3_instr.png")


# ---------------------------------------------------------------------------------------------- fig4
def fig4_ladder():
    lad = S["ladder"]
    rate = lad["mac_per_cycle_per_ap"]
    cyc = lad["cycles_per_instruction"]
    rows = [
        ("INT8 矩阵 (16 × 16 × 16)", rate["int8_tops"], f"一条指令 {cyc['int8']:.0f} 个周期", RED),
        ("BF16 / FP16 矩阵 (16 × 16 × 16)", rate["bf16_tflops"], f"一条指令 {cyc['bf16']:.0f} 个周期", ORANGE),
        ("TF32 矩阵 (16 × 16 × 8)", rate["tf32_tflops"], f"一条指令 {cyc['tf32']:.0f} 个周期", GOLD),
        ("FP32 矩阵 (16 × 16 × 4)", rate["fp32_matrix_tflops"], f"一条指令约 {cyc['fp32_matrix']:.0f} 个周期", BLUE),
        ("FP32 矢量 (64 条通路)", rate["fp32_vector_tflops"], "不做矩阵指令", GREEN),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ys = list(range(len(rows)))[::-1]
    for y, (name, v, note, color) in zip(ys, rows):
        ax.barh(y, v, height=0.58, color=color, alpha=0.9)
        ax.text(v + 30, y, f"{v:,}", va="center", ha="left", fontsize=8.2, color=DARK, fontweight="bold")
        ax.text(v + 330, y, note, va="center", ha="left", fontsize=7.0, color="#3f5f78")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.set_xlim(0, 3100)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("每个 AP 每个时钟周期的乘加次数", fontsize=8.0)
    ax.set_title("五条计算通路:INT8 张量是 FP32 矢量的 31 倍", fontsize=9.6, pad=8)
    ax.grid(axis="x", color="#f0f0f0", lw=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.5, -0.04, "由平台文档的峰值除以 104 个 AP 和反推的 1.315 GHz 得到;张量四行的指令周期数是按各自形状折算的。",
             ha="center", fontsize=6.4, color=GRAY)
    fig.subplots_adjust(left=0.30, right=0.99, top=0.88, bottom=0.22)
    save(fig, "fig4_ladder.png")


if __name__ == "__main__":
    fig1_units()
    fig2_regs()
    fig3_instr()
    fig4_ladder()
