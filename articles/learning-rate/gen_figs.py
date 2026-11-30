#!/usr/bin/env python3
"""Figures for the article on what the learning rate does to training.

fig1_quadratic.png  one quadratic bowl, four learning rates: converge, land in one step, oscillate, diverge
fig2_gates.png      the repository's two gates: a scale gate that will not move even at 50x lr,
                    and a rotation gate that moves at 10x
fig3_loss.png       Qwen3-1.7B fine-tune at lr 1e-4: the validation loss falls the whole time

Numbers come from bench/calc_summary.json (calc.py) and bench/raw.json (extract.py).
Run:  python3 gen_figs.py  ->  ./images/
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
R = json.load(open(os.path.join(HERE, "bench", "raw.json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------------------------------------- fig1
def fig1_quadratic():
    q = C["quadratic"]
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    style = {"0.5": (GREEN, "0.5 倍:每步减半"), "1.0": (BLUE, "1.0 倍:一步到谷底"),
             "1.5": (ORANGE, "1.5 倍:来回跳,但收敛"), "2.1": (RED, "2.1 倍:越过 2,发散")}
    for key in ("0.5", "1.0", "1.5", "2.1"):
        pts = q["trajectories"][key]
        col, label = style[key]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3.2, lw=1.3, color=col, label=label)
    ax.axhline(0, color="#bbbbbb", lw=0.8, ls=(0, (4, 3)))
    ax.axhline(1, color="#e6e6e6", lw=0.8)
    ax.text(8.15, 0.06, "谷底", fontsize=7.2, color=GRAY, va="bottom", ha="right")
    ax.set_xlim(-0.15, 8.3)
    ax.set_ylim(-2.5, 2.5)
    ax.set_xlabel("步", fontsize=8.2)
    ax.set_ylabel(r"参数取值 $\theta$", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title(r"同一个二次型,$L=1$:学习率乘 1 和乘 2 是两边", fontsize=9.6, pad=8)
    ax.legend(fontsize=7.2, loc="lower left", handlelength=1.6, borderaxespad=0.2)
    clean(ax)
    fig.text(0.5, -0.02, "推导:损失取 (1/2)Lθ²,更新是 θ ← (1 − ηL)θ。|1 − ηL| < 1 收敛,等于 1 原地跳,大于 1 越跳越大。",
             ha="center", fontsize=6.8, color=GRAY)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.17)
    save(fig, "fig1_quadratic.png")


# ---------------------------------------------------------------------------------------------- fig2
def fig2_gates():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1, 1]})
    one = R["scale_gate_1x"]["series"]
    f50 = R["scale_gate_50x"]["series"]
    f50p = R["scale_gate_50x_penalty"]["series"]
    a.plot([p[0] for p in one], [p[1] for p in one], lw=1.6, color=BLUE, label="1 倍学习率,6000 步")
    a.plot([p[0] for p in f50], [p[1] for p in f50], lw=1.6, color=RED, marker="o", ms=3.2, label="50 倍学习率,800 步")
    a.plot([p[0] for p in f50p], [p[1] for p in f50p], lw=1.6, color=ORANGE, marker="s", ms=3.2,
           label="50 倍,外加 0.05 的价格")
    a.annotate("0.119 → 0.121", (one[-1][0], one[-1][1]), (one[-1][0] - 1900, one[-1][1] + 0.006),
               fontsize=7.0, color=BLUE)
    a.annotate("0.122 → 0.126", (f50[-1][0], f50[-1][1]), (f50[-1][0] + 260, f50[-1][1] + 0.004),
               fontsize=7.0, color=RED)
    a.annotate("0.104 → 0.098", (f50p[-1][0], f50p[-1][1]), (f50p[-1][0] + 260, f50p[-1][1] - 0.006),
               fontsize=7.0, color=ORANGE)
    a.set_xlim(0, 6300)
    a.set_ylim(0.09, 0.135)
    a.set_xlabel("步", fontsize=8.0)
    a.set_ylabel("门的均值", fontsize=8.0)
    a.tick_params(labelsize=7.0)
    a.set_title("缩放门:学习率放大 50 倍也不动", fontsize=9.0, pad=6)
    a.legend(fontsize=6.6, loc="lower left", handlelength=1.4, borderaxespad=0.2)
    a.grid(axis="y", color="#eeeeee", lw=0.7)
    clean(a)

    rot = R["rotation_gate_10x"]["series"]
    b.plot([p[0] for p in rot], [p[1] for p in rot], lw=1.6, color=GREEN, marker="o", ms=3.2)
    b.annotate("0.219", (rot[0][0], rot[0][1]), (rot[0][0] + 300, rot[0][1] + 0.006), fontsize=7.0, color=GREEN)
    lo = min(rot, key=lambda p: p[1])
    b.annotate(f"最低 {lo[1]:.3f}", (lo[0], lo[1]), (lo[0] + 300, lo[1] - 0.012), fontsize=7.0, color=GREEN)
    b.annotate("0.147", (rot[-1][0], rot[-1][1]), (rot[-1][0] - 1200, rot[-1][1] + 0.012), fontsize=7.0, color=GREEN)
    b.set_xlim(0, 12500)
    b.set_ylim(0.05, 0.25)
    b.set_xlabel("步", fontsize=8.0)
    b.set_ylabel("门的角度 / π", fontsize=8.0)
    b.tick_params(labelsize=7.0)
    b.set_title("同一个门改成旋转:10 倍学习率就动了", fontsize=9.0, pad=6)
    b.grid(axis="y", color="#eeeeee", lw=0.7)
    clean(b)

    fig.suptitle("门学不学得动,先看这个参数在损失里有没有坡", fontsize=9.8, y=1.03)
    fig.text(0.5, -0.03, "两组实验的纵轴不是同一个量:左边是缩放门的取值,右边是旋转门的角度除以 π。左图的横轴 6000 步,右图 12000 步。",
             ha="center", fontsize=6.6, color=GRAY)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig2_gates.png")


# ---------------------------------------------------------------------------------------------- fig3
def fig3_loss():
    fix = C["val_loss"]["qwen3_fixed_val"]["series"]
    ctl = C["val_loss"]["qwen3_control_val"]["series"]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.plot([p[0] for p in ctl], [p[1] for p in ctl], lw=1.6, color=BLUE, marker="o", ms=3.2, label="不循环,一直训")
    ax.plot([p[0] for p in fix], [p[1] for p in fix], lw=1.6, color=ORANGE, marker="s", ms=3.2, label="中间块循环两次")
    ax.annotate(f"{fix[0][1]:.2f}", (fix[0][0], fix[0][1]), (fix[0][0] + 120, fix[0][1] + 0.012), fontsize=7.2, color=ORANGE)
    ax.annotate(f"{fix[-1][1]:.2f}", (fix[-1][0], fix[-1][1]), (fix[-1][0] - 380, fix[-1][1] + 0.03), fontsize=7.2, color=ORANGE)
    ax.annotate(f"{ctl[-1][1]:.2f}", (ctl[-1][0], ctl[-1][1]), (ctl[-1][0] + 260, ctl[-1][1] - 0.004), fontsize=7.2,
                color=BLUE, va="center")
    ax.set_xlim(600, 9300)
    ax.set_ylim(1.20, 1.60)
    ax.set_xlabel("步", fontsize=8.2)
    ax.set_ylabel("验证损失", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("Qwen3-1.7B,lr 1e-4,Adafactor:验证损失一路降", fontsize=9.6, pad=8)
    ax.legend(fontsize=7.2, loc="upper right", handlelength=1.6)
    ax.grid(axis="y", color="#eeeeee", lw=0.7)
    clean(ax)
    fig.text(0.5, -0.02, "这条曲线看不出模型还剩下多少通用能力; 同一个学习率下在窄语料上跑 1000 步, HumanEval 从 0.622 到 0.000。",
             ha="center", fontsize=6.6, color=GRAY)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.19)
    save(fig, "fig3_loss.png")


# ---------------------------------------------------------------------------------------------- fig4
def fig4_industry():
    rows = C["industry"]["rows"]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.axhspan(4e-5, 1.2e-3, color="#eef5fb", zorder=0)
    ax.axhspan(5.5e-3, 1.6e-2, color="#fdf1ec", zorder=0)
    ax.text(5.6, 1.4e-2, "Adafactor / AdaFactor", fontsize=7.4, color=ORANGE, va="top", ha="left")
    ax.text(5.6, 4.4e-5, "Adam / AdamW", fontsize=7.4, color=BLUE, va="bottom", ha="left")
    marks = {"adam": ("o", BLUE, "Adam / AdamW"), "adafactor": ("s", ORANGE, "Adafactor")}
    # 每个点的标注位置, 和需要换行的文字; 两个 7B 点重合, 合成一个标签
    layout = {
        "GPT-3 175B": (0.72, 1.35, "GPT-3 175B"),
        "LLaMA 2 7B": (0.80, 0.62, "LLaMA 2 7B\nOLMo 2 7B"),
        "OLMo 2 7B": (1.0, 0.62, ""),
        "OLMo 2 13B": (1.0, 1.28, "OLMo 2 13B"),
        "LLaMA 2 70B": (1.0, 1.28, "LLaMA 2 70B"),
        "DeepSeek-V3 671B": (0.72, 0.78, "DeepSeek-V3 671B"),
        "T5-11B": (1.0, 0.72, "T5-11B"),
        "PaLM 540B": (0.62, 1.02, "PaLM 540B"),
    }
    for r in rows:
        m, col, _ = marks[r["group"]]
        ax.plot([r["params_b"]], [r["lr"]], marker=m, ms=6, color=col, ls="none")
        dx, dy, text = layout.get(r["model"], (1.0, 1.1, r["model"]))
        if text:
            ax.text(r["params_b"] * dx, r["lr"] * dy, text, fontsize=6.4, color=DARK, linespacing=1.25)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5, 1100)
    ax.set_ylim(3.5e-5, 2e-2)
    ax.set_xlabel(r"参数量 (十亿, 对数轴)", fontsize=8.2)
    ax.set_ylabel(r"峰值学习率 (对数轴)", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("公开配方:峰值学习率按优化器分两簇,不按模型大小", fontsize=9.6, pad=8)
    ax.grid(color="#f0f0f0", lw=0.7)
    clean(ax)
    fig.text(0.5, -0.02, "同一优化器里也有一倍的差别:LLaMA 2 从 7B 到 70B 减半,OLMo 2 从 7B 到 13B 乘 3。",
             ha="center", fontsize=6.6, color=GRAY)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.20)
    save(fig, "fig4_industry.png")


if __name__ == "__main__":
    fig1_quadratic()
    fig2_gates()
    fig3_loss()
    fig4_industry()
