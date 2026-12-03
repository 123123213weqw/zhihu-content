#!/usr/bin/env python3
"""DeepInfer 一篇的图。

fig1_arch.png     系统长什么样:E/P/D 三段部署,3FS 上的 KV,四个负载均衡器
fig2_eplb.png     (a) 合成负载下,16 张卡的负载,加冗余专家前后  (b) 冗余专家数和不均衡度的关系
fig3_dspark.png   (a) 每步验证几个草稿 token  (b) 变长验证换来的吞吐
fig4_swa.png      SWA 重放:精确重算和只重放 128 个 token,差多少
fig5_scope.png    开源边界:开了什么,留了什么;六个仓库各管哪一段
fig6_timeline.png 从 2025 年 2 月到 2026 年 12 月

数字都来自 bench/calc_summary.json(由 calc.py 写出)。官方数字标了出处,合成负载的图会注明。
运行:python3 gen_figs.py -> ./images/
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Noto Serif CJK JP", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})
BLUE, RED, GREEN, GRAY, ORANGE, PURP, GOLD = "#2288CC", "#BB3333", "#117733", "#666666", "#d97742", "#995588", "#b8922e"
calc = json.load(open(os.path.join(HERE, "bench", "calc_summary.json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, fc="#ffffff", ec=GRAY, color="#222222", fs=8.8, lw=1.0):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color, zorder=4, linespacing=1.45)


def arrow(ax, p1, p2, color=GRAY, lw=1.1, style="-|>"):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                                      shrinkA=2, shrinkB=2, mutation_scale=10), zorder=2)


def fmt(x):
    return "{:,}".format(int(round(x)))


def fig1_arch():
    fig, ax = plt.subplots(figsize=(13.4, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.set_axis_off()
    box(ax, 1.5, 6.3, 2.2, 0.85, "请求\n(API 协议)", fc="#f2f2f2")
    box(ax, 4.3, 6.3, 2.4, 0.85, "入口\n前缀匹配、路由", fc="#e8f0f8")
    box(ax, 7.4, 6.3, 2.6, 0.85, "负载均衡\nP / D / VE 各一个", fc="#fbe7d8")
    box(ax, 11.5, 6.3, 2.5, 0.85, "存储\n3FS + KV store", fc="#e7f2e8")
    box(ax, 2.3, 4.0, 2.2, 1.0, "视觉编码器\n1 张 GPU/实例", fc="#ffffff", ec=GREEN)
    box(ax, 6.2, 4.0, 2.8, 1.0, "Prefill\nEP2–8 / DP2–8\n8 卡机", fc="#ffffff", ec=BLUE)
    box(ax, 10.3, 4.0, 3.1, 1.0, "Decode\nEP64–128 / DP64–128\n超节点", fc="#ffffff", ec=RED)
    arrow(ax, (2.6, 6.3), (3.1, 6.3))
    arrow(ax, (5.5, 6.3), (6.1, 6.3))
    arrow(ax, (7.0, 6.0), (5.2, 4.55), color=BLUE)
    arrow(ax, (7.9, 6.0), (9.4, 4.55), color=RED)
    arrow(ax, (6.9, 5.95), (2.7, 4.55), color=GREEN)
    arrow(ax, (7.6, 4.0), (8.75, 4.0), color=GRAY)
    ax.text(8.17, 4.22, "传 KV", ha="center", fontsize=8.4, color=GRAY)
    arrow(ax, (10.3, 4.5), (10.3, 5.85), color=GREEN, style="<|-|>")
    ax.text(10.45, 5.2, "读/写", ha="left", fontsize=8.4, color=GREEN)
    ax.text(7.0, 2.75, "块 KV 缓存:100 PiB SSD,agent 留 72 小时,chatbot 留 7 天", ha="center", fontsize=9.2)
    ax.text(7.0, 2.2, "SWA KV:留在产生它的机器的主机内存里,跨机命中走 400G VLAN", ha="center", fontsize=9.2, color=GRAY)
    ax.text(7.0, 1.45, "把 P 和 D 拆开:两段的 batch 形状、显存瓶颈完全不同,分开部署才能各自调到最优",
            ha="center", fontsize=9.2, color="#333333")
    ax.set_title("DeepSeek V4.1 Flash 推理系统的形状(按官方部署 Q&A 画,不是实测)", fontsize=10.5)
    save(fig, "fig1_arch.png")


def fig2_eplb():
    toy = calc["eplb_toy"]
    sweep = toy["sweep"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    # (a) 加 4 个冗余专家前后,每张卡的负载
    r4 = [s for s in sweep if s["redundant_per_rank"] == 4][0]
    # 用 sweep 里保存的 picks 重算每卡负载:从 calc_summary 拿不到分卡明细,这里用相对量画
    # 以不均衡度乘以平均值作为最慢卡,平均值归一成 1
    labels = ["不加冗余", "每卡 4 个冗余"]
    lbs = [sweep[0]["moe_lb"], r4["moe_lb"]]
    xs = np.arange(2)
    a.bar(xs, lbs, color=[GRAY, GREEN], width=0.5)
    a.axhline(1.0, color=GRAY, lw=0.9, ls="--")
    a.text(-0.42, 1.08, "理想 = 1", ha="left", fontsize=8.8, color=GRAY)
    for x, v in zip(xs, lbs):
        a.text(x, v + 0.12, "%.2f" % v, ha="center", fontsize=10)
    a.set_xticks(xs)
    a.set_xticklabels(labels)
    a.set_ylabel("最慢卡 / 平均(越小越匀)")
    a.set_ylim(0, max(lbs) * 1.18)
    a.set_title("(a) 合成负载:128 个专家、16 张卡,前几个专家特别热", fontsize=10)

    # (b) 冗余专家数和 lb
    rs = [s["redundant_per_rank"] for s in sweep]
    lb = [s["moe_lb"] for s in sweep]
    b.plot(rs, lb, "o-", color=BLUE, lw=1.4, ms=4)
    b.axhline(1.0, color=GRAY, lw=0.8, ls="--")
    for r, v in zip(rs, lb):
        if r in (0, 1, 4, 8):
            b.annotate("%.2f" % v, xy=(r, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.4)
    b.set_xlabel("每张卡给几个冗余专家")
    b.set_ylabel("最慢卡 / 平均")
    b.set_title("(b) 冗余越多越匀,但每多一个就多占一份权重显存", fontsize=10)
    b.grid(alpha=0.25, lw=0.5)
    fig.suptitle("用仓库里那份 EPLB 贪心算法,在一组合成负载上跑出来的(不是线上数据)", fontsize=9.6, y=1.02)
    fig.tight_layout()
    save(fig, "fig2_eplb.png")


def fig3_dspark():
    rows = calc["dspark"]["rows"]
    conc = [r["conc"] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.3))
    a.plot(conc, [r["fixed_verified"] for r in rows], "s--", color=GRAY, lw=1.2, ms=5, label="固定验 5 个")
    a.plot(conc, [r["dyn_verified"] for r in rows], "o-", color=BLUE, lw=1.5, ms=4.5, label="按接受率挑着验")
    a.plot(conc, [r["fixed_accepted"] for r in rows], "s:", color=GRAY, lw=1.0, ms=4, label="固定 5:平均被接受几个")
    a.plot(conc, [r["dyn_accepted"] for r in rows], "o:", color=GREEN, lw=1.1, ms=4, label="变长:平均被接受几个")
    a.set_xlabel("每张卡上同时跑的序列数")
    a.set_ylabel("每步的草稿 token 数")
    a.set_title("(a) 验证的少了,接受的几乎没少", fontsize=10)
    a.legend(fontsize=8.4, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
    a.grid(alpha=0.25, lw=0.5)

    gains = [r["gain_pct"] for r in rows]
    cols = [RED if g < 0 else GREEN for g in gains]
    b.bar(conc, gains, color=cols, width=4.5)
    for x, g in zip(conc, gains):
        b.text(x, g + (0.4 if g >= 0 else -0.9), "%+.1f%%" % g, ha="center", fontsize=8.6)
    b.axhline(0, color="#333333", lw=0.8)
    b.set_xlabel("每张卡上同时跑的序列数")
    b.set_ylabel("吞吐变化(对固定 5)")
    b.set_ylim(min(gains) - 2.5, max(gains) + 2.5)
    b.set_title("(b) 并发越高,变长验证越划算", fontsize=10)
    b.grid(axis="y", alpha=0.25, lw=0.5)
    fig.suptitle("官方给的 Open-PerfectBlend 数据(65K 上下文,EP64/DP64);不是我们测的", fontsize=9.4, y=1.02)
    fig.tight_layout()
    save(fig, "fig3_dspark.png")


def fig4_swa():
    s = calc["swa"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 3.9), gridspec_kw={"width_ratios": [1, 1.35]})
    labels = ["精确重算\n(2,560 个 token)", "只重放\n(128 个 token)"]
    vals = [s["exact_bytes"], s["per_seq_bytes"]]
    a.bar([0, 1], vals, color=[GRAY, GREEN], width=0.5)
    for x, v in zip([0, 1], vals):
        a.text(x, v * 1.12, "%.1f MB" % (v / 1e6) if v > 1e6 else "%.2f MB" % (v / 1e6), ha="center", fontsize=9.4)
    a.set_yscale("log")
    a.set_ylim(1e5, max(vals) * 12)
    a.set_xticks([0, 1])
    a.set_xticklabels(labels, fontsize=8.8)
    a.set_ylabel("每个序列要重算的 SWA KV(字节)")
    a.set_title("(a) 差 %.1f 倍" % s["exact_over_replay"], fontsize=10)

    b.set_axis_off()
    b.set_xlim(0, 10)
    b.set_ylim(0, 6)
    b.add_patch(FancyBboxPatch((0.4, 3.6), 9.2, 0.9, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#f2f2f2", ec=GRAY))
    b.text(5.0, 4.05, "前缀(已经算过,从 KV 缓存里读)", ha="center", va="center", fontsize=9)
    b.add_patch(FancyBboxPatch((0.4, 2.2), 9.2, 0.9, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#fbe7d8", ec=ORANGE))
    b.text(5.0, 2.65, "窗口 128 个 + 最多 6 个回溯余量", ha="center", va="center", fontsize=9)
    b.add_patch(FancyBboxPatch((0.4, 0.8), 9.2, 0.9, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#ffffff", ec=GREEN))
    b.text(5.0, 1.25, "新来的后缀(照常算)", ha="center", va="center", fontsize=9)
    b.text(5.0, 5.35, "SWA 只缺最近这一段:重放 128 个 token,把窗口截在重放段里", ha="center", fontsize=9.6)
    b.text(5.0, 0.2, "重算成本变成常数,和上下文多长、多少层都无关", ha="center", fontsize=9.2, color=GRAY)
    save(fig, "fig4_swa.png")


def fig5_scope():
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.set_axis_off()
    ax.text(3.4, 7.55, "开源的", ha="center", fontsize=11, color=GREEN)
    ax.text(10.6, 7.55, "没开的", ha="center", fontsize=11, color=RED)
    open_items = ["引擎运行时(调度、采样、结构化输出)", "算子:FlashMLA / DeepGEMM / DeepEP\n/ DeepSelect / TileKernels", "EPLB 的贪心算法参考实现", "变长投机验证、SWA 重放"]
    closed_items = ["KV 缓存系统(3FS 上的 kvcache-store)", "VE / Prefill / Decode 拆分编排", "跨数据并行副本的负载均衡"]
    for i, t in enumerate(open_items):
        box(ax, 3.4, 6.3 - i * 1.35, 5.4, 1.05, t, fc="#e7f2e8", ec=GREEN, fs=8.8)
    for i, t in enumerate(closed_items):
        box(ax, 10.6, 6.0 - i * 1.5, 5.6, 1.1, t, fc="#fbeaea", ec=RED, fs=8.8)
    ax.text(7.0, 0.55, "README 原话:一个完整的推理服务还缺 KV 缓存系统、P/D 拆分编排、跨副本负载均衡——这三块没在这次开源里",
            ha="center", fontsize=9.0, color=GRAY)
    ax.set_title("DeepInfer 这次开了什么(按 README 和部署 Q&A)", fontsize=10.5)
    save(fig, "fig5_scope.png")


def fig6_timeline():
    events = [
        ("2025.02", "DeepEP、FlashMLA、3FS 等\n一批训练/推理组件开源"),
        ("2025.09", "FlashMLA 第一次放昇腾 950\n算子(prefill 410 TFLOPS)"),
        ("2026.10", "DeepInfer 开源(Apache-2.0)\n配套 deepseek-recipe"),
        ("2026.11", "FlashMLA 昇腾融合算子\n(425 TFLOPS);DeepEP-Ascend\nV1.1、DeepGEMM-Ascend 发版"),
        ("2026.12", "DeepInfer 补昇腾运行时\n(259 个文件),次日修 bug"),
    ]
    fig, ax = plt.subplots(figsize=(13.2, 3.6))
    ax.set_xlim(-0.5, len(events) - 0.5)
    ax.set_ylim(0, 3.2)
    ax.set_axis_off()
    ax.plot([0, len(events) - 1], [1.5, 1.5], color=GRAY, lw=1.4, zorder=1)
    for i, (when, what) in enumerate(events):
        up = i % 2 == 0
        y = 2.35 if up else 0.65
        ax.plot([i], [1.5], "o", color=BLUE if i < 2 else RED, ms=7, zorder=3)
        ax.plot([i, i], [1.5, y + (-0.18 if up else 0.18)], color=GRAY, lw=0.9, zorder=2)
        ax.text(i, y, what, ha="center", va="center", fontsize=8.6, linespacing=1.35)
        ax.text(i, 1.5 + (0.16 if up else -0.16), when, ha="center", va="bottom" if up else "top",
                fontsize=9.2, color=BLUE if i < 2 else RED, fontweight="bold")
    save(fig, "fig6_timeline.png")


if __name__ == "__main__":
    fig1_arch()
    fig2_eplb()
    fig3_dspark()
    fig4_swa()
    fig5_scope()
    fig6_timeline()
