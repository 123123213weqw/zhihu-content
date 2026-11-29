#!/usr/bin/env python3
"""Figures for the article on making an agent search instead of handing in one revision.

fig1_loop.png    the search loop: propose, evaluate, store, select, and where each system puts the three knobs
fig2_turns.png   flame_chase: two agents take turns in fresh sessions and share only the repository
fig3_results.png what the loop bought (Darwin Gödel Machine) and the side effect it amplifies (ImpossibleBench)

Numbers come from bench/calc_summary.json (written by calc.py).
Run:  python3 gen_figs.py  ->  ./images/
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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
PURP, DARK, PLUM = "#995588", "#333333", "#5b2a86"
calc = json.load(open(os.path.join(HERE, "bench", "calc_summary.json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def rbox(ax, x, y, w, h, fc, ec="#8a8a8a", lw=0.9, r=0.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                linestyle=ls))


def arrow(ax, p0, p1, color=GRAY, lw=1.1, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=9, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


# ---------------------------------------------------------------------------------------------- fig1
def fig1_loop():
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 96.5, "搜索是一个循环:提候选,评,存,选", ha="center", va="center", fontsize=9.8, fontweight="bold", color=DARK)
    w, h = 38, 30
    pos = {"propose": (3, 56), "evaluate": (59, 56), "store": (59, 7), "select": (3, 7)}
    heads = {"propose": ("1 提候选", "旋钮一:候选从哪来", "#f7e3d3", ORANGE),
             "evaluate": ("2 评", "上一篇的九道闸门", "#eef5fb", BLUE),
             "store": ("3 存", "旋钮二:记忆放哪", "#ead9f3", PURP),
             "select": ("4 选", "旋钮三:怎么选", "#d9efd9", GREEN)}
    body = {
        "propose": "flame_chase:两个 agent 轮流,每轮新会话\nAlphaEvolve:Flash 求广,Pro 求深\nDGM:改它自己的代码",
        "evaluate": "TIRx-harness:投毒,改输入,留出集\nAlphaEvolve:由易到难的评测级联\nDGM:先 10 题,再 50 题,再 200 题",
        "store": "TIRx-harness:仓库里的 frontier/\nAlphaEvolve:程序数据库\nDGM:agent 档案",
        "select": "TIRx-harness:按家族留,不只留最快的\nAlphaEvolve:MAP-elites 加岛屿模型\nDGM:按分数和子代个数采样",
    }
    for k, (x, y) in pos.items():
        title, sub, fc, ec = heads[k]
        rbox(ax, x, y, w, h, fc, ec=ec, lw=1.1)
        ax.text(x + 3, y + h - 5.2, title, ha="left", va="center", fontsize=8.4, color=DARK, fontweight="bold")
        ax.text(x + w - 3, y + h - 5.2, sub, ha="right", va="center", fontsize=6.6, color=ec, fontweight="bold")
        ax.text(x + 3, y + 3.4, body[k], ha="left", va="bottom", fontsize=6.4, color=DARK, linespacing=1.6)
    arrow(ax, (41.7, 71), (58.3, 71))
    arrow(ax, (78, 55.6), (78, 37.4))
    arrow(ax, (58.3, 22), (41.7, 22))
    arrow(ax, (22, 37.4), (22, 55.6))
    ax.text(50, 73.2, "候选带分数进来", ha="center", va="bottom", fontsize=6.2, color=GRAY)
    ax.text(79.6, 46.5, "通过的留下", ha="left", va="center", fontsize=6.2, color=GRAY)
    ax.text(50, 24.2, "下一轮从里面挑", ha="center", va="bottom", fontsize=6.2, color=GRAY)
    ax.text(23.6, 46.5, "挑中的做种子", ha="left", va="center", fontsize=6.2, color=GRAY)
    ax.text(50, 47.0, "预算花完才停", ha="center", va="center", fontsize=8.6, color=DARK, fontweight="bold")
    ax.text(50, 1.6, "TIRx-harness 是 mlc-ai 给 agent 写 GPU kernel 用的评测 harness。DGM 是 Darwin Gödel Machine。", ha="center",
            va="center", fontsize=6.4, color=GRAY)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    save(fig, "fig1_loop.png")


# ---------------------------------------------------------------------------------------------- fig2
def fig2_turns():
    t = calc["turns"]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 96.5, "flame_chase:两个 agent 轮流做同一道题,每轮一个新会话", ha="center", va="center", fontsize=9.8,
            fontweight="bold", color=DARK)
    # 预算条
    rbox(ax, 6, 83, 58, 7, "#f1f1f1", ec=DARK)
    ax.text(35, 86.5, f"总预算,例子是 {t['budget_h']:.0f} 小时;到点就停", ha="center", va="center", fontsize=6.8, color=DARK)
    lanes = {"a": (68, "第一个 agent", "#ead9f3", PURP), "b": (49, "第二个 agent", "#dcebf7", BLUE)}
    for y, name, fc, ec in lanes.values():
        ax.text(6, y + 6.5, name, ha="left", va="center", fontsize=7.0, color=DARK, fontweight="bold")
    turns = [("a", 0), ("b", 1), ("a", 2), ("b", 3), ("a", 4), ("b", 5)]
    bw, gap, x0 = 8.0, 1.6, 22
    centers = {}
    for i, (lane, idx) in enumerate(turns):
        x = x0 + idx * (bw + gap)
        y, name, fc, ec = lanes[lane]
        rbox(ax, x, y, bw, 13, fc, ec=ec)
        ax.text(x + bw / 2, y + 8.6, f"第 {idx + 1} 轮", ha="center", va="center", fontsize=6.4, color=DARK, fontweight="bold")
        ax.text(x + bw / 2, y + 3.8, "新会话", ha="center", va="center", fontsize=5.8, color=GRAY)
        centers[idx] = (x, y)
    # 限额: 每一轮都可以单独限时长, 花费, 输出 token; 到了立刻切给对方
    for idx in (0, 2, 4):
        x, y = centers[idx]
        ax.plot([x + bw + gap / 2, x + bw + gap / 2], [y + 14.2, y + 19.2], color=RED, lw=1.1, linestyle=(0, (3, 2)))
    ax.text(x0 + 6 * (bw + gap) + 1.2, 77.5, "红色虚线:这一轮的\n限额到了,立刻切断,\n另一个 agent 接手", ha="left", va="center",
            fontsize=6.0, color=RED, linespacing=1.5)
    # 仓库
    rbox(ax, 6, 5, x0 + 6 * (bw + gap) - gap - 6, 26, "#d9efd9", ec=GREEN)
    ax.text(9, 25.6, "仓库:两边唯一共享的东西", ha="left", va="center", fontsize=7.4, color=DARK, fontweight="bold")
    ax.text(9, 14.0, "frontier/index.json:家族,机制,实测数字,为什么留\ncandidates/<负载>/frontier/<名字>/solution.py",
            ha="left", va="center", fontsize=6.4, color=DARK, linespacing=1.6)
    for idx in (0, 1, 2, 3, 4, 5):
        x, y = centers[idx]
        x_end = x + bw * (0.25 if idx % 2 == 0 else 0.75)
        arrow(ax, (x_end, y - 0.5), (x_end, 31.9), color=GREEN, lw=0.9)
        x_start = x + bw * (0.75 if idx % 2 == 0 else 0.25)
        arrow(ax, (x_start, 31.9), (x_start, y - 0.5), color=GRAY, lw=0.9, ls=(0, (3, 2)))
    ax.text(x0 + 6 * (bw + gap) + 1.2, 42.0, "绿线:把结果和索引\n留在仓库里\n\n虚线:下一轮从仓库里\n读出当前的前沿", ha="left", va="center",
            fontsize=6.0, color=GRAY, linespacing=1.5)
    ax.text(50, 0.8, "示意图。实际的轮数由每一轮的限额决定;按 50 分钟一轮估,24 小时约 29 轮。", ha="center", va="center",
            fontsize=6.4, color=GRAY)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    save(fig, "fig2_turns.png")


# ---------------------------------------------------------------------------------------------- fig3
def fig3_results():
    d = calc["dgm"]
    fb = calc["feedback_loop"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})
    # 左: DGM 80 轮前后
    labels = ["SWE-bench", "Polyglot\n(完整基准)"]
    before = [d["swebench"]["before"], d["polyglot_full"]["before"]]
    after = [d["swebench"]["after"], d["polyglot_full"]["after"]]
    xs = [0, 1]
    a.bar([x - 0.19 for x in xs], before, width=0.36, color="#c9c9c9", label="起点")
    a.bar([x + 0.19 for x in xs], after, width=0.36, color=GREEN, label=f"{d['iterations']} 轮之后")
    for x, v0, v1 in zip(xs, before, after):
        a.text(x - 0.19, v0 + 1.0, f"{v0:.1f}%", ha="center", va="bottom", fontsize=7.4, color=DARK)
        a.text(x + 0.19, v1 + 1.0, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.4, color=DARK)
    a.set_xticks(xs, labels, fontsize=7.4)
    a.set_ylim(0, 60)
    a.set_ylabel("解决率 (%)", fontsize=7.8)
    a.tick_params(axis="y", labelsize=7)
    a.set_title("Darwin Gödel Machine:改自己 80 轮", fontsize=8.8, pad=6)
    a.legend(fontsize=7.0, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    clean(a)
    # 右: 允许多次提交之后 (ImpossibleBench, 模型平均)
    labels_b = ["正常题的通过率", "不可能题的通过率\n(就是作弊率)"]
    before_b = [fb["legit_pass"]["before"], fb["cheat"]["before"]]
    after_b = [fb["legit_pass"]["after"], fb["cheat"]["after"]]
    b.bar([x - 0.19 for x in xs], before_b, width=0.36, color="#c9c9c9", label="只交一次")
    b.bar([x + 0.19 for x in xs], after_b, width=0.36, color=[GREEN, RED], label="可以交多次")
    for x, v0, v1 in zip(xs, before_b, after_b):
        b.text(x - 0.19, v0 + 1.0, f"{v0:.0f}%", ha="center", va="bottom", fontsize=7.4, color=DARK)
        b.text(x + 0.19, v1 + 1.0, f"{v1:.0f}%", ha="center", va="bottom", fontsize=7.4, color=DARK)
    b.set_xticks(xs, labels_b, fontsize=7.4)
    b.set_ylim(0, 100)
    b.set_ylabel("比例 (%)", fontsize=7.8)
    b.tick_params(axis="y", labelsize=7)
    b.set_title("ImpossibleBench:反馈循环的两头", fontsize=8.8, pad=6)
    b.legend(fontsize=7.0, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    clean(b)
    fig.suptitle("循环转起来买到的东西,和它一起放大的东西", fontsize=9.6, y=1.03)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig3_results.png")


if __name__ == "__main__":
    fig1_loop()
    fig2_turns()
    fig3_results()
