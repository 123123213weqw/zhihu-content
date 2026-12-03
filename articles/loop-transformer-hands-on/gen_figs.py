#!/usr/bin/env python3
"""Loop Transformer 实践一篇的图。数字全部来自 bench/calc_summary.json(calc.py 写出),这里不另算。

fig1_arms.png      三个栈怎么夹住 loop;从零训练五个臂的损失和答对率
fig2_synthetic.png 合成任务:循环几遍才解得开;探针读出"一遍一跳"
fig3_schedule.png  第四种预算:对照组的学习率调度一换,loop 的领先就没了
fig4_identity.png  层不是可互换的:消融、换成邻居或远处的权重
fig5_rate.png      继续预训练:loop 的优势跟着优化器和学习率变号
fig6_params.png    损失对参数量:稠密模型是一条曲线,每个 loop 都在曲线下方
fig7_timeline.png  仓库的五天

运行: python3 gen_figs.py -> ./images/
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Noto Serif CJK JP", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.linewidth": 0.8,
    "axes.unicode_minus": False,
    "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})
BLUE, RED, GREEN, GRAY, ORANGE, PURP, GOLD, LIGHT = "#2288CC", "#BB3333", "#117733", "#666666", "#d97742", "#995588", "#b8922e", "#d6e6f4"
c = json.load(open(os.path.join(HERE, "bench", "calc_summary.json")))
SC, SYN, SCH, ID, PRE, TL = c["scratch"], c["synthetic"], c["schedule"], c["identity"], c["pretrain"], c["timeline"]
WIN = {"2_6": "前段 2:6", "5_9": "前段 5:9", "9_13": "中段 9:13", "17_21": "后段 17:21"}
WC = {"2_6": BLUE, "5_9": RED, "9_13": GREEN, "17_21": PURP}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, fc="#ffffff", ec=GRAY, color="#222222", fs=8.8, lw=1.0):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color, zorder=4, linespacing=1.45)


def arrow(ax, p1, p2, color=GRAY, lw=1.1, style="-|>"):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=2, shrinkB=2, mutation_scale=10), zorder=2)


# ---- 图 1:三个栈夹住 loop ------------------------------------------------------------------------------------------------
def fig1_arms():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.05, 1]})
    a.set_xlim(0, 10)
    a.set_ylim(-0.8, 10.7)
    a.set_axis_off()

    def stack(x, n_distinct, passes, fc, ec, y0, h=0.28, gap=0.05):
        for i in range(passes):
            second = i >= n_distinct
            a.add_patch(Rectangle((x - 0.55, y0 + i * (h + gap)), 1.1, h, fc="#ffffff" if second else fc,
                                  ec=ec, lw=0.9, ls="--" if second else "-", zorder=3))

    # 三根柱子:12 层一遍、12 层两遍、24 层一遍。高度都按遍数画,24 遍的从下往上撑满
    top = 9.6
    step = 0.33
    stack(1.5, 12, 12, "#c9ced4", GRAY, top - 12 * step, h=0.28)
    stack(5.0, 12, 24, LIGHT, BLUE, top - 24 * step + 0.04, h=0.28)
    stack(8.5, 24, 24, "#c9ced4", GRAY, top - 24 * step + 0.04, h=0.28)
    a.text(1.5, 10.1, "dense-12", ha="center", fontsize=10)
    a.text(5.0, 10.1, "loop-12x2", ha="center", fontsize=10, color=BLUE)
    a.text(8.5, 10.1, "dense-24", ha="center", fontsize=10)
    a.text(1.5, 0.55, "42.5M 参数\n每 token 走 12 遍", ha="center", va="top", fontsize=8.8, linespacing=1.4)
    a.text(5.0, 0.55, "42.5M 参数\n每 token 走 24 遍", ha="center", va="top", fontsize=8.8, linespacing=1.4, color=BLUE)
    a.text(8.5, 0.55, "84.9M 参数\n每 token 走 24 遍", ha="center", va="top", fontsize=8.8, linespacing=1.4)
    a.annotate("", xy=(5.55, top - 12 * step + 0.3), xytext=(5.55, top - 0.25), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=0.9))
    a.text(5.68, top - 6 * step, "同一批权重\n再跑一遍", ha="left", va="center", fontsize=8.6, color=BLUE, linespacing=1.4)
    ymid = top - 12 * step + 1.0
    a.annotate("", xy=(4.3, ymid), xytext=(2.3, ymid), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=0.9))
    a.text(3.3, ymid + 0.22, "同参数", ha="center", fontsize=8.8, color=GRAY)
    a.annotate("", xy=(7.6, ymid), xytext=(6.6, ymid), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=0.9))
    a.text(7.1, ymid + 0.22, "同遍数", ha="center", fontsize=8.8, color=GRAY)
    a.set_title("(a) 两个稠密模型把 loop 夹在中间(只算层里的参数,不含词嵌入)", fontsize=10)

    names = ["dense-24", "mid-12", "loop-12x2", "adjacent-12x2", "dense-12"]
    labels = ["dense-24(24 层一遍)", "mid-12(中间 8 层跑两遍)", "loop-12x2(12 层跑两遍)", "adjacent-12x2(相邻两层连跑两遍)", "dense-12(12 层一遍)"]
    cols = [GRAY, GREEN, BLUE, ORANGE, "#9aa0a6"]
    loss = [SC["arms"][n]["loss"]["mean"] for n in names]
    acc = [SC["arms"][n]["valid"]["mean"] for n in names]
    ys = np.arange(len(names))
    b.hlines(ys, 0.385, loss, color=cols, lw=1.2, alpha=0.7)
    b.plot(loss, ys, "o", color="none", ms=0)
    for y, v, col in zip(ys, loss, cols):
        b.plot([v], [y], "o", color=col, ms=8)
        b.text(v + 0.0012, y, "%.4f" % v, va="center", fontsize=9.2)
    b.set_yticks(ys)
    b.set_yticklabels(labels, fontsize=8.8)
    b.set_ylim(len(names) - 0.5, -0.5)
    for y, a_ in zip(ys, acc):
        b.text(0.4468, y, "答对 %.1f%%" % (a_ * 100), va="center", ha="right", fontsize=8.8, color="#333333")
    b.set_xlim(0.385, 0.4485)
    b.set_xlabel("held-out 解答上的损失(越低越好;横轴从 0.385 起)")
    b.set_title("(b) 从随机权重训练 24,000 步,三种子均值(adjacent 一个种子)", fontsize=10)
    b.grid(axis="x", alpha=0.25, lw=0.5)
    fig.suptitle("同参数对照要做成三臂:loop 对 dense-12 是同参数,对 dense-24 是同遍数(数据:results/math_scratch)", fontsize=9.6, y=1.0)
    fig.tight_layout()
    save(fig, "fig1_arms.png")


# ---- 图 2:合成任务 ---------------------------------------------------------------------------------------------------------
def fig2_synthetic():
    hops = list(range(1, 9))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    for key, lab, col, mk in (("loop 4 layers x6", "4 层循环 6 遍,3.2M 参数", BLUE, "o"),
                              ("plain 16 layers", "16 层各不相同,12.7M 参数", GREEN, "s"),
                              ("plain 24 layers", "24 层各不相同,19.0M 参数", GRAY, "^")):
        v = [SYN[key]["ptr%d" % h]["mean"] for h in hops]
        a.plot(hops, v, marker=mk, color=col, lw=1.4, ms=5, label=lab)
    a.axhline(1 / 9, color=GRAY, lw=0.8, ls="--")
    a.text(7.9, 1 / 9 + 0.03, "随机猜 1/9", ha="right", fontsize=8.6, color=GRAY)
    a.set_xticks(hops)
    a.set_xlabel("指针要追几跳")
    a.set_ylabel("准确率")
    a.set_ylim(0, 1.12)
    a.set_title("(a) 课程表只教到 4 跳:三种子均值,24,000 步", fontsize=10)
    a.legend(fontsize=8.4, loc="center right")
    a.grid(alpha=0.25, lw=0.5)

    rows = SYN["readable_after_pass"]
    keys = ["start", "after 1 hop", "after 2 hops", "after 3 hops", "after 4 hops"]
    m = np.array([rows["rows"][k] for k in keys])
    im = b.imshow(m, cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            b.text(j, i, "%.2f" % m[i, j], ha="center", va="center", fontsize=9.2, color="#ffffff" if m[i, j] > 0.6 else "#222222")
    b.set_xticks(range(5))
    b.set_xticklabels(["第 1 遍后", "第 2 遍后", "第 3 遍后", "第 4 遍后", "第 5 遍后"], fontsize=8.8)
    b.set_yticks(range(5))
    b.set_yticklabels(["起点", "走 1 跳后", "走 2 跳后", "走 3 跳后", "走 4 跳后"], fontsize=8.8)
    b.set_title("(b) 线性探针能从第 k 遍之后的状态里读出\"走到第 k 跳\"", fontsize=10)
    for spine in b.spines.values():
        spine.set_visible(False)
    fig.suptitle("指针追踪:4 层的块循环 L 遍,刚好解 L 跳。每个格子是探针在 4 跳题上的读出准确率(README 第 2 节,probe_loop.py)", fontsize=9.2, y=1.02)
    fig.tight_layout()
    save(fig, "fig2_synthetic.png")


# ---- 图 3:第四种预算是调度 -------------------------------------------------------------------------------------------------
def fig3_schedule():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.5), sharey=True)
    for w in ("5_9", "17_21", "9_13", "2_6"):
        for ax, key in ((a, "by_step_long"), (b, "by_step_sched")):
            st = sorted(int(k) for k in SCH["windows"][w][key])
            v = [SCH["windows"][w][key][str(s)] for s in st]
            ax.plot(st, v, color=WC[w], lw=1.8 if w == "2_6" else 1.2, label=WIN[w])
    for ax in (a, b):
        ax.axhline(0, color="#333333", lw=0.9)
        ax.axvline(2000, color=GRAY, lw=0.8, ls=":")
        ax.set_xlabel("训练步数(两边读过的 token 一样多)")
        ax.grid(alpha=0.25, lw=0.5)
    a.set_ylabel("loop 的损失 − 稠密模型的损失(正数:loop 更差)")
    a.legend(fontsize=8.6, loc="upper right")
    a.set_title("(a) 稠密模型按自己的 3600 步余弦训练:三个窗口越过零线", fontsize=10)
    b.set_title("(b) 稠密模型按 loop 的 3086 步余弦训练:没有一个越过", fontsize=10)
    a.text(2010, a.get_ylim()[1], "第 2000 步", ha="left", va="top", fontsize=8.4, color=GRAY)
    fig.suptitle("SmolLM2-1.7B,TinyStories,4 层的块跑两遍,四窗口三种子均值。第 1500 步起 96 次评估里,(b) 落后 95 次", fontsize=9.4, y=1.02)
    fig.tight_layout()
    save(fig, "fig3_schedule.png")


# ---- 图 4:层不是可互换的 ---------------------------------------------------------------------------------------------------
def fig4_identity():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
    cols = {"SmolLM2-1.7B": BLUE, "Qwen3-1.7B": RED, "SmolLM-135M": GREEN}
    for model, col in cols.items():
        ab = ID[model]["ablate"]
        xs = sorted(int(k.split()[-1]) for k in ab)
        ys = [ab["ablate %d" % x] for x in xs]
        a.plot(xs, ys, "o-", color=col, lw=1.1, ms=3.6, label=model)
    a.set_yscale("symlog", linthresh=0.1)
    a.axhline(0, color="#333333", lw=0.8)
    a.set_xlabel("拿掉第几层(0 起数)")
    a.set_ylabel("拿掉一层后损失增加多少")
    a.set_title("(a) 拿掉一层要付多少:头两层和最后一层贵,中间便宜", fontsize=10)
    a.legend(fontsize=8.6)
    a.grid(alpha=0.25, lw=0.5)

    models = ["SmolLM2-1.7B", "Qwen3-1.7B", "SmolLM-135M"]
    kinds = [("twin_next_median", "换成下一层的权重", "#9ec5e6"), ("twin_far_median", "换成隔 8 层的权重", "#5a8fc0"), ("twin_back_median", "把 8 层之前的权重搬过来", "#2d5f8a")]
    xs = np.arange(len(models))
    wdt = 0.26
    for i, (key, lab, col) in enumerate(kinds):
        vals = [ID[m].get(key) or 0 for m in models]
        b.bar(xs + (i - 1) * wdt, vals, width=wdt, color=col, label=lab)
        for x, m in zip(xs + (i - 1) * wdt, models):
            v = ID[m].get(key)
            b.text(x, (v or 0) + 0.03, "%.2f" % v if v else "未测", ha="center", va="bottom", fontsize=8.2)
    b.set_xticks(xs)
    b.set_xticklabels(["SmolLM2\n24 层", "Qwen3\n28 层", "SmolLM-135M\n30 层"], fontsize=8.8)
    b.set_ylabel("换掉一层后损失增加多少(中位数)")
    b.set_title("(b) 权重换掉:邻居能替,隔 8 层不能;方向反过来更便宜", fontsize=10)
    b.legend(fontsize=8.2, loc="upper left")
    b.set_ylim(0, 2.3)
    b.grid(axis="y", alpha=0.25, lw=0.5)
    fig.suptitle("训练好的模型,不做任何训练,只动层的权重(128 个验证块, TinyStories)", fontsize=9.4, y=1.02)
    fig.tight_layout()
    save(fig, "fig4_identity.png")


# ---- 图 5:继续预训练里,loop 的优势跟着优化器变号 ---------------------------------------------------------------------------
def fig5_rate():
    by = PRE["by_optimizer_rate"]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    for optim, col, mk in (("adamw", BLUE, "o"), ("adafactor", RED, "s")):
        pts = sorted((float(k.split("@")[1]), v) for k, v in by.items() if k.startswith(optim))
        x = [p[0] for p in pts]
        yf = [p[1]["equal_flops"]["mean"] for p in pts]
        ys = [p[1]["equal_steps"]["mean"] for p in pts]
        ax.plot(x, yf, marker=mk, color=col, lw=1.5, ms=6, label="%s,同算力" % ("AdamW" if optim == "adamw" else "Adafactor"))
        ax.plot(x, ys, marker=mk, mfc="#ffffff", color=col, lw=1.0, ms=5.5, ls="--", label="%s,同步数" % ("AdamW" if optim == "adamw" else "Adafactor"))
        for xi, yi in zip(x, yf):
            if optim == "adamw" and xi < 4e-6:          # 2.5e-6:右上方
                off, ha = ((-8, 9), "right")
            elif optim == "adamw" and xi < 8e-6:        # 5e-6:贴近零线,标在左下方,躲开两条虚线
                off, ha = ((-9, -15), "right")
            elif optim == "adamw" and xi < 1.5e-5:      # 1e-5:实线往右下走,标签放到空心点正下方
                off, ha = ((0, -28), "center")
            elif yi < 0:                                # 同步数的空心点在正下方,标签放到右下
                off, ha = ((10, -16), "left")
            else:
                off, ha = ((0, 8), "center")
            ax.annotate("%+.4f" % yi, xy=(xi, yi), xytext=off, textcoords="offset points", ha=ha, fontsize=8.2, color=col)
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xscale("log")
    ax.set_xticks([2.5e-6, 5e-6, 1e-5, 2e-5])
    ax.set_xticklabels(["2.5e-6", "5e-6", "1e-5", "2e-5"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("学习率")
    ax.set_ylabel("loop − 对照(负数:loop 更好)")
    ax.set_ylim(-0.0165, 0.0065)
    ax.set_title("Qwen3-1.7B 继续预训练 8000 万 token,第二遍挂在零初始化的门后面(门最后开到 1.5% 左右)\nloop 比对照好多少:实心是同算力,空心是同步数。换优化器,符号就翻", fontsize=9.6)
    ax.legend(fontsize=8.4, loc="lower left", ncol=2)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    save(fig, "fig5_rate.png")


# ---- 图 6:损失对参数量 -----------------------------------------------------------------------------------------------------
def fig6_params():
    arms = SC["arms"]
    eq = SC["equivalent_dense_m"]
    dense = ["dense-6", "dense-8", "dense-12", "dense-16", "dense-20", "dense-24"]
    loops = [("loop-6x4", "loop-6x4:6 层跑 4 遍", ORANGE), ("loop-8x3", "loop-8x3:8 层跑 3 遍", RED),
             ("loop-12x2", "loop-12x2:12 层跑 2 遍", BLUE), ("adjacent-12x2", "adjacent-12x2:相邻两层连跑", GOLD),
             ("mid-12", "mid-12:中间 8 层跑 2 遍", GREEN), ("mid-12x3", "mid-12x3:中间 8 层跑 3 遍", PURP)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})

    def p0(name):   # 种子 0 的终点损失,所有臂在种子 0 上都跑完了
        return arms[name]["loss_values"][0]

    xs = [arms[n]["params_body"] / 1e6 for n in dense]
    ys = [p0(n) for n in dense]
    a.plot(xs, ys, "o-", color="#333333", lw=1.4, ms=5, label="稠密模型,每层各不相同")
    for n, lab, col in loops:
        x, y = arms[n]["params_body"] / 1e6, p0(n)
        a.plot([x], [y], marker="D", color=col, ms=6.5, ls="none", label=lab)
    x, y = arms["dense-12 at 48k steps"]["params_body"] / 1e6, p0("dense-12 at 48k steps")
    a.plot([x - 2.6], [y], marker="*", color="#111111", ms=12, ls="none", label="dense-12 多训一倍步数(和 loop 同算力)")
    a.annotate("", xy=(x - 0.4, y), xytext=(x - 2.0, y), arrowprops=dict(arrowstyle="-", color="#111111", lw=0.7))
    a.text(x - 3.2, y + 0.004, "%.4f" % y, ha="right", va="center", fontsize=8.6)
    for n, lab, col in loops:
        left = n == "adjacent-12x2"                    # 这个点贴着稠密曲线,标签放左边
        a.text(arms[n]["params_body"] / 1e6 + (-1.0 if left else 1.0), p0(n), "%.4f" % p0(n), va="center",
               ha="right" if left else "left", fontsize=8.2, color=col)
    a.set_xlim(14, 100)
    a.set_ylim(0.393, 0.468)
    a.set_xlabel("参数量(百万,只算层里的矩阵,不含词嵌入)")
    a.set_ylabel("held-out 解答上的损失(种子 0)")
    a.set_title("(a) 稠密模型连成一条曲线,每个 loop 都落在曲线下方", fontsize=10)
    a.legend(fontsize=8.2, loc="upper right")
    a.grid(alpha=0.25, lw=0.5)

    names = ["loop-6x4", "loop-8x3", "loop-12x2", "adjacent-12x2", "mid-12", "mid-12x3"]
    labels = ["loop-6x4", "loop-8x3", "loop-12x2", "adjacent-12x2", "mid-12", "mid-12x3"]
    cols = [ORANGE, RED, BLUE, GOLD, GREEN, PURP]
    ys = np.arange(len(names))
    own = [eq[n]["params_m"] for n in names]
    dense_m = [eq[n]["dense_m"] if eq[n]["dense_m"] else 92 for n in names]
    b.barh(ys - 0.17, own, height=0.32, color="#c9ced4", label="自己的参数")
    b.barh(ys + 0.17, dense_m, height=0.32, color=cols, label="损失相同的稠密模型")
    for y, o, d, n in zip(ys, own, dense_m, names):
        b.text(o + 1, y - 0.17, "%.1fM" % o, va="center", fontsize=8.4)
        b.text(d + 1, y + 0.17, ("%.0fM" % d) if eq[n]["dense_m"] else "> 85M", va="center", fontsize=8.4)
    b.set_yticks(ys)
    b.set_yticklabels(labels, fontsize=8.8)
    b.invert_yaxis()
    b.set_xlim(0, 108)
    b.set_xlabel("参数量(百万)")
    b.set_title("(b) 同样的损失,稠密模型要多少参数", fontsize=10)
    b.legend(fontsize=8.4, loc="upper right", bbox_to_anchor=(1.0, 0.62))
    b.grid(axis="x", alpha=0.25, lw=0.5)
    fig.suptitle("从随机权重在数学应用题上训练 393M token(24,000 步):(b) 在 (a) 的稠密曲线上按损失插值", fontsize=9.4, y=1.02)
    fig.tight_layout()
    save(fig, "fig6_params.png")


# ---- 图 7:五天时间线 -------------------------------------------------------------------------------------------------------
MILESTONES = [  # 提交,图上的话
    ("edbe02b", "首次提交:合成任务\n和三种门"), ("818b033", "1.7B 上做\n同算力 retrofit"), ("ac949c1", "GSM8K 思维模式\n(后撤回)"),
    ("cfdd45b", "层扫描、共享代价\n(部分后撤回)"), ("ed598a4", "撤回 GSM8K 一节:\n是生成上限"), ("5b3eb6d", "三种子 +\n配对 bootstrap"),
    ("45ff7e3", "层按深度分工,\n不按功能"), ("82f33c8", "窗口等宽:\n位置值 0.003–0.007"), ("9db473d", "清洗训练池\n后重跑"),
    ("0557b0c", "GSM8K 评估\n快 25 倍"), ("853d543", "数学与代码:\n五臂两种子"), ("d085bc9", "继续预训练:\n种子 1 没复现"),
    ("08cfe63", "优势随优化器\n翻号"), ("22a37b0", "第二遍值\n0.0002 nats"), ("4a79211", "从零训练:\n同参数对照"),
    ("3ccb861", "撤回第 13 节:\n是调度"), ("de83de2", "同算力的稠密\n模型领先"), ("53999b0", "三遍的结果在\nGSM-Plus 上确认"),
]


def fig7_timeline():
    by_hash = {x["hash"]: x for x in TL["commits"]}
    t0 = datetime.strptime(TL["first"], "%Y-%m-%d %H:%M")
    t1 = datetime.strptime(TL["last"], "%Y-%m-%d %H:%M")
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    span = (t1 - t0).total_seconds() / 3600
    ax.set_xlim(-5.5, span + 1.5)
    ax.set_ylim(-3.6, 3.5)
    ax.set_axis_off()
    # 每天一条底色,写上当天提交数
    day0 = t0.date()
    from datetime import timedelta
    d = day0
    while d <= t1.date():
        s = (datetime.combine(d, datetime.min.time()) - t0).total_seconds() / 3600
        e = s + 24
        n = TL["per_day"].get(d.isoformat(), 0)
        if (d - day0).days % 2 == 0:
            ax.add_patch(Rectangle((s, -3.6), 24, 7.1, fc="#f3f3f3", ec="none", zorder=0))
        ax.text((max(s, -5.5) + min(e, span)) / 2, 3.05, "%d 日,%d 个提交" % (d.day, n), ha="center", fontsize=8.8, color=GRAY)
        d += timedelta(days=1)
    ax.plot([0, span], [0, 0], color=GRAY, lw=1.4, zorder=1)
    seen_day = set()
    for i, (h, text) in enumerate(MILESTONES):
        tm = datetime.strptime(by_hash[h]["when"], "%Y-%m-%d %H:%M")
        x = (tm - t0).total_seconds() / 3600
        tlab = "%d 日 %02d:%02d" % (tm.day, tm.hour, tm.minute) if tm.day not in seen_day else "%02d:%02d" % (tm.hour, tm.minute)
        seen_day.add(tm.day)
        up, far = i % 2 == 0, i % 4 >= 2          # 四个高度轮换:上近、下近、上远、下远
        retract = "撤回" in text or "没复现" in text or "翻号" in text
        col = RED if retract else BLUE
        ax.plot([x], [0], "o", color=col, ms=6.5, zorder=3)
        y = (2.05 if far else 1.05) * (1 if up else -1)
        ax.plot([x, x], [0, y + (-0.12 if up else 0.12)], color=GRAY, lw=0.8, zorder=2)
        ax.text(x, y + (0.08 if up else -0.08), text, ha="center", va="bottom" if up else "top", fontsize=7.9, color=col, linespacing=1.3)
        ax.text(x, -0.2 if up else 0.2, tlab, ha="center", va="top" if up else "bottom", fontsize=7.4, color=GRAY)
    ax.set_title("gated-loops 仓库从第一次提交到 53999b0:%d 个提交,%.0f 小时;红色是撤回和没复现的结果(数据:git log)" % (TL["n_commits"], TL["hours"]), fontsize=9.8)
    fig.tight_layout()
    save(fig, "fig7_timeline.png")


if __name__ == "__main__":
    fig1_arms()
    fig2_synthetic()
    fig3_schedule()
    fig4_identity()
    fig5_rate()
    fig6_params()
    fig7_timeline()
