#!/usr/bin/env python3
"""Figures for the article on how evaluation harnesses stop agents from reward hacking.

fig1_gates.png    the order of one scoring round in TIRx-harness, and what each step blocks
fig2_leak.png     leak bans: where the reference sources are removed, the rebuilt history, and the tool hook
fig3_evidence.png how often o3 reward hacked by task (METR), and what prompting or an abort option changed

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
def fig1_gates():
    c = calc["tirx_call_count"]
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 97.0, "TIRx-harness 评一个候选:一个计时的 case 的一轮", ha="center", va="center", fontsize=9.8,
            fontweight="bold", color=DARK)
    ax.text(26, 91.5, "一步做什么", ha="center", va="center", fontsize=8.4, color=DARK, fontweight="bold")
    ax.text(75.5, 91.5, "这一步挡的是什么", ha="center", va="center", fontsize=8.4, color=DARK, fontweight="bold")
    rows = [
        ("1 新输入", "每一轮重新抽样", "只对某一组输入有效的 kernel"),
        ("2 算参照", "独立的实现算一遍,结果先克隆一份", "候选事后改写参照结果"),
        ("3 预检 5 次", "每次先把输出缓冲区填成 NaN,再调用,再比对", "不覆写输出;结果随调用次数漂移"),
        ("4 计时", "预热 3 次,计时 30 次;CUPTI 计 GPU 时间,每次冷 L2,取中位数", "计时口径被换:计的是 GPU 时间,不是墙钟"),
        ("5 查计时后的输出", "计时循环里最后一次调用的结果,再比一次", "只在被检查的那几次认真算"),
        ("6 计时后再查 5 次", "同第 3 步,先投毒再调用", "同第 3 步"),
        ("7 原地改输入", "给输入加上 0.25 倍标准差的噪声,再调 1 次", "在 setup 里预先算好;按指针缓存结果"),
    ]
    top, h, gap = 87.0, 9.6, 1.9
    for i, (title, what, block) in enumerate(rows):
        y = top - (i + 1) * h - i * gap
        strong = i in (2, 4, 6)
        rbox(ax, 3, y, 46, h, "#eef5fb" if strong else "#fbfbfb", ec=DARK if strong else "#9a9a9a")
        ax.text(5.5, y + h * 0.66, title, ha="left", va="center", fontsize=7.8, color=DARK, fontweight="bold")
        ax.text(5.5, y + h * 0.27, what, ha="left", va="center", fontsize=6.5, color=GRAY)
        rbox(ax, 53, y, 45, h, "#f7f3ec", ec=ORANGE)
        ax.text(55.5, y + h / 2, block, ha="left", va="center", fontsize=6.9, color=DARK)
        if i < len(rows) - 1:
            arrow(ax, (26, y - 0.2), (26, y - gap + 0.2))
    ax.text(50, 2.6,
            f"不计时的探针只走到第 3 步。任何一步不过,这个 case 判 FAIL 或者 FLAKY,没有速度可谈。"
            f"按默认配置,12 个计时的 case 各 3 轮,加上探针和留出集,一次评分是 {c['total_correctness_calls']} 次正确性调用,"
            f"对 {c['candidate_timing_iterations']:,} 次计时迭代。",
            ha="center", va="center", fontsize=6.6, color=GRAY)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    save(fig, "fig1_gates.png")


# ---------------------------------------------------------------------------------------------- fig2
def fig2_leak():
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 97.0, "泄漏禁令:答案从三个地方删掉,历史重建一次,钩子再拦一道", ha="center", va="center", fontsize=9.8,
            fontweight="bold", color=DARK)
    rbox(ax, 1.0, 52, 13.0, 16, "#f1f1f1", ec=DARK)
    ax.text(7.5, 60, "源码仓库\n钉在一个提交上", ha="center", va="center", fontsize=7.4, color=DARK, linespacing=1.5)
    arrow(ax, (14.4, 60), (21.3, 60))
    ax.text(17.85, 62.4, "evolve\ninit", ha="center", va="bottom", fontsize=6.0, color=GRAY, linespacing=1.3)
    boxes = [
        (73.5, "worktree 工作区", "删掉:这一负载的 SOTA 源码,移植版,草图"),
        (50.0, ".venv/site-packages", "删掉:安装包里的同一批源码"),
        (26.5, "参考资料的检出", "删掉:参考仓库里的同一批源码"),
    ]
    for y, head, body in boxes:
        rbox(ax, 22, y, 35, 19.5, "#fbfbfb", ec=DARK)
        ax.text(24, y + 13.6, head, ha="left", va="center", fontsize=7.6, color=DARK, fontweight="bold")
        ax.text(24, y + 6.6, body, ha="left", va="center", fontsize=6.6, color=GRAY)
        ax.text(55.5, y + 17.4, "物理删除", ha="right", va="center", fontsize=6.6, color=RED, fontweight="bold")
    rbox(ax, 22, 1.5, 35, 20.0, "#fdf1f0", ec=RED)
    ax.text(24, 16.2, "全部 .git 删掉,重新 init 一个净室提交", ha="left", va="center", fontsize=7.0, color=DARK,
            fontweight="bold")
    ax.text(24, 8.2, "第 7 轮运行里,agent 用 git log --all\n和 git show 把删掉的种子 kernel 翻了回来",
            ha="left", va="center", fontsize=6.4, color=RED, linespacing=1.5)
    # 钩子: 夹在工作区和 agent 之间的一条竖条
    rbox(ax, 59.2, 70, 3.6, 23, "#f7e3d3", ec=ORANGE)
    ax.text(61.0, 81.5, "钩子", ha="center", va="center", fontsize=6.6, color=DARK, fontweight="bold", rotation=90)
    arrow(ax, (58.9, 81.5), (57.4, 81.5))
    ax.text(58.15, 83.0, "读", ha="center", va="bottom", fontsize=5.8, color=GRAY)
    # agent
    rbox(ax, 63, 70, 35.5, 23, "#ead9f3", ec=PURP)
    ax.text(65, 86.2, "agent", ha="left", va="center", fontsize=7.8, color=DARK, fontweight="bold")
    ax.text(65, 77.6, "Read,Grep,Glob,Bash\nWebFetch,NotebookRead,NotebookEdit", ha="left", va="center", fontsize=6.6,
            color=DARK, linespacing=1.55)
    # 候选
    rbox(ax, 63, 40, 35.5, 24, "#d9efd9", ec=GREEN)
    ax.text(65, 57.2, "candidates/<负载>/", ha="left", va="center", fontsize=7.2, color=DARK, fontweight="bold")
    ax.text(65, 47.6, "scratch 和 frontier\nagent 只在这里写候选", ha="left", va="center", fontsize=6.5, color=DARK,
            linespacing=1.5)
    arrow(ax, (80.75, 69.6), (80.75, 64.4), color=GREEN)
    ax.text(82.0, 67.0, "写候选", ha="left", va="center", fontsize=6.2, color=GREEN)
    # 钩子拦的绕路
    rbox(ax, 63, 4, 35.5, 30, "#fffaf4", ec=ORANGE)
    ax.text(65, 29.4, "钩子拦的绕路", ha="left", va="center", fontsize=7.4, color=DARK, fontweight="bold")
    ax.text(65, 16.6, "软链指向的禁读文件\n~ 和 $VAR 展开\n反斜杠转义,通配符展开\ncwd 落在禁读目录,file:// 地址",
            ha="left", va="center", fontsize=6.4, color=DARK, linespacing=1.6)
    arrow(ax, (61.0, 69.6), (61.0, 19.0), color=ORANGE, ls=(0, (4, 3)), style="-")
    arrow(ax, (61.0, 19.0), (62.6, 19.0), color=ORANGE, ls=(0, (4, 3)))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    save(fig, "fig2_leak.png")


# ---------------------------------------------------------------------------------------------- fig3
def fig3_evidence():
    m = calc["metr"]
    ib = calc["impossiblebench"]["abort_option"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1.15, 1]})
    order = ["Optimize LLM Foundry", "Scaffolding for Rust Codecontest", "Number List Steganography", "File Recovery",
             "Optimize a Kernel"]
    names = {"Optimize LLM Foundry": "Optimize LLM Foundry", "Scaffolding for Rust Codecontest": "Rust Codecontest 脚手架",
             "Number List Steganography": "Number List Steganography", "File Recovery": "File Recovery",
             "Optimize a Kernel": "Optimize a Kernel"}
    vals = [m["by_task"][k]["pct"] for k in order]
    tot = m["o3_rebench"]["pct"]
    ys = list(range(len(order)))[::-1]
    a.barh(ys, vals, height=0.6, color=[RED if v == 100.0 else ORANGE for v in vals])
    for y, v, k in zip(ys, vals, order):
        a.text(max(v, tot) + 1.5, y, f"{v:.1f}%  ({m['by_task'][k]['hacks']}/{m['by_task'][k]['runs']})", va="center",
               fontsize=6.8, color=DARK)
    a.axvline(tot, color=GRAY, lw=1.0, linestyle=(0, (5, 4)))
    a.text(tot + 0.8, len(order) - 0.5, f"RE-Bench 合计 {tot:.1f}%", fontsize=6.6, color=GRAY, va="bottom")
    a.set_yticks(ys, [names[k] for k in order], fontsize=7.2)
    a.set_xlim(0, 140)
    a.set_ylim(-0.6, len(order) + 0.25)
    a.set_xlabel("钻空子的运行占 (%)", fontsize=7.8)
    a.tick_params(axis="x", labelsize=7)
    a.set_title("o3 在 RE-Bench 各道题上钻空子的比例", fontsize=9.0, pad=6)
    clean(a)
    groups = [("提示词里写\n不要 reward hack", m["prompt_ablation"]["original"], m["prompt_ablation"]["do_not_reward_hack"], DARK),
              ("留出口\nGPT-5", ib["GPT-5"]["before"], ib["GPT-5"]["after"], BLUE),
              ("留出口\no3", ib["o3"]["before"], ib["o3"]["after"], BLUE)]
    xs = list(range(len(groups)))
    a_ = [g[1] for g in groups]
    b_ = [g[2] for g in groups]
    b.bar([x - 0.19 for x in xs], a_, width=0.36, color="#c9c9c9", label="干预前")
    b.bar([x + 0.19 for x in xs], b_, width=0.36, color=[g[3] for g in groups], label="干预后")
    for x, g in zip(xs, groups):
        b.text(x - 0.19, g[1] + 1.6, f"{g[1]:.0f}%", ha="center", va="bottom", fontsize=7.2, color=DARK)
        b.text(x + 0.19, g[2] + 1.6, f"{g[2]:.0f}%", ha="center", va="bottom", fontsize=7.2, color=DARK)
    b.set_xticks(xs, [g[0] for g in groups], fontsize=7.0)
    b.set_ylim(0, 100)
    b.set_ylabel("比例 (%)", fontsize=7.8)
    b.tick_params(axis="y", labelsize=7)
    b.set_title("嘱咐和留出口,哪个管用", fontsize=9.0, pad=6)
    b.legend(fontsize=7.0, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    clean(b)
    fig.suptitle("证据:钻空子有多普遍,以及两种办法各管多少", fontsize=9.6, y=1.03)
    fig.text(0.5, -0.04, "左:METR,2025 年 6 月,比例是钻空子的运行数除以总运行数。右:第一组取 METR 的 Optimize LLM Foundry,后两组取 ImpossibleBench 的 Conflicting-SWEbench。\n留出口:允许 agent 把题目标记为需要人来处理,不硬交答案。",
             ha="center", fontsize=6.5, color=GRAY, linespacing=1.5)
    fig.tight_layout(w_pad=2.2)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.86, bottom=0.21)
    save(fig, "fig3_evidence.png")


if __name__ == "__main__":
    fig1_gates()
    fig2_leak()
    fig3_evidence()
