#!/usr/bin/env python3
"""git 快照一篇的图。

fig1_objects.png   小仓库的对象图:(a) 第一次提交的 8 个对象  (b) 改了一个文件再提交, 新增的 4 个是红的, 灰的是和上一次提交共用的
fig2_depth.png     (a) 文件放在第 d 层目录下, 改它一次新增几个对象  (b) 一张表里的一条记录长什么样
fig3_patch.png     一个文件的 N 个版本:(a) 四种存法各占多少  (b) 取一版各要多久
fig4_copy.png      (a) 连着 100 个提交: 每次复制整个目录, 对上 git 新增的对象  (b) 两版之间改了什么: 逐个文件比, 对上 git diff
fig5_real.png      git 自己的仓库:(a) 对象按类型  (b) 全部展开对盘上实占  (c) 一个提交带来多少个新对象
fig6_chain.png     20 个提交: 改掉第 10 个的说明, 后面哪些哈希变了
fig7_status.png    (a) 暂存区里的一条记录  (b) 一棵大树上 add 和 status 各要多久

每个数都来自 bench/calc_summary.json(由 calc.py 写出)。
运行:  python3 gen_figs.py   ->  ./images/
"""
from __future__ import annotations

import json
import os

import numpy as np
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
    "font.size": 9.5,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})
BLUE, RED, GREEN, GRAY, ORANGE, PURP, GOLD = "#2288CC", "#BB3333", "#117733", "#666666", "#d97742", "#995588", "#b8922e"
LIGHT = "#e9e9e9"
calc = json.load(open(os.path.join(HERE, "bench", "calc_summary.json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def short(sha, n=7):
    return sha[:n]


def fmt(x):
    return "{:,}".format(int(round(x)))


def mb_text(b):
    if b < 1e6:
        return "%.0f KB" % (b / 1e3)
    if b < 1e9:
        return "%.1f MB" % (b / 1e6)
    return "%.2f GB" % (b / 1e9)


def ms_text(s):
    if s >= 0.1:
        return "%.2f 秒" % s
    if s < 1e-3:
        return "%.0f 微秒" % (s * 1e6)
    if s < 1:
        return "%.1f 毫秒" % (s * 1e3)
    return "%.2f 秒" % s


def box(ax, x, y, w, h, text, fc="#ffffff", ec=GRAY, color="#222222", lw=1.0, fs=8.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color, zorder=4, linespacing=1.4)


def arrow(ax, p1, p2, color=GRAY, lw=1.0, ls="-"):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                                      shrinkA=0, shrinkB=0, mutation_scale=9), zorder=2)


def fig1_objects():
    g = calc["tiny"]["graph"]
    a = calc["tiny"]["change_one"]["after"]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.6))
    for ax in axes:
        ax.set_xlim(0, 12)
        ax.set_ylim(0.2, 10.3)
        ax.set_axis_off()
    blobs = ((1.5, "README.md"), (4.6, "docs/guide.md"), (7.5, "src/main.py"), (10.4, "src/util.py"))
    root_y, sub_y, blob_y, blob_w = 6.9, 4.1, 1.4, 2.75

    # (a) 第一次提交
    ax = axes[0]
    box(ax, 6, 9.4, 5.2, 1.25, "提交  %s\n指向根目录的树 %s" % (short(g["commit"]), short(g["root_tree"])), fc="#f6f6f6")
    box(ax, 6, root_y, 6.0, 2.0, "树(根目录)  %s\nREADME.md → %s\ndocs/ → %s\nsrc/ → %s" % (
        short(g["root_tree"]), short(g["blobs"]["README.md"]), short(g["docs_tree"]), short(g["src_tree"])), fc="#f6f6f6")
    box(ax, 3.6, sub_y, 3.2, 1.1, "树(docs/)  %s\nguide.md → %s" % (short(g["docs_tree"]), short(g["blobs"]["docs/guide.md"])), fc="#f6f6f6")
    box(ax, 8.6, sub_y, 3.3, 1.1, "树(src/)  %s\nmain.py → %s\nutil.py → %s" % (
        short(g["src_tree"]), short(g["blobs"]["src/main.py"]), short(g["blobs"]["src/util.py"])), fc="#f6f6f6")
    for x, name in blobs:
        box(ax, x, blob_y, blob_w, 1.0, "文件内容  %s\n%s" % (short(g["blobs"][name]), name.split("/")[-1]), fc="#ffffff", ec=BLUE, fs=8.4)
    arrow(ax, (6, 8.77), (6, 7.9))
    arrow(ax, (4.4, 5.9), (1.6, blob_y + 0.5)); arrow(ax, (5.4, 5.9), (3.9, sub_y + 0.55))
    arrow(ax, (6.8, 5.9), (8.2, sub_y + 0.55))
    arrow(ax, (3.9, 3.55), (4.6, blob_y + 0.5)); arrow(ax, (7.9, 3.55), (7.6, blob_y + 0.5)); arrow(ax, (9.3, 3.55), (10.3, blob_y + 0.5))
    ax.text(6, 0.45, "8 个对象: 1 个提交, 3 张表, 4 份文件内容", ha="center", va="center", fontsize=9.5)

    # (b) 改了 src/util.py 之后
    ax = axes[1]
    box(ax, 7.6, 9.4, 5.2, 1.25, "新提交  %s\n指向新的根目录的树 %s" % (short(a["commit"]), short(a["root_tree"])), fc="#fbeaea", ec=RED)
    box(ax, 1.9, 9.4, 3.2, 1.0, "上一个提交\n%s" % short(g["commit"]), fc="#ffffff", ec=GRAY, ls="--", color=GRAY)
    arrow(ax, (5.0, 9.4), (3.5, 9.4), color=GRAY, ls="--")
    ax.text(4.25, 9.72, "parent", ha="center", fontsize=8, color=GRAY)
    box(ax, 6, root_y, 6.0, 2.0, "树(根目录)  %s\nREADME.md → %s\ndocs/ → %s\nsrc/ → %s" % (
        short(a["root_tree"]), short(g["blobs"]["README.md"]), short(g["docs_tree"]), short(a["src_tree"])), fc="#fbeaea", ec=RED)
    box(ax, 3.6, sub_y, 3.2, 1.1, "树(docs/)  %s\nguide.md → %s" % (short(g["docs_tree"]), short(g["blobs"]["docs/guide.md"])), fc="#f6f6f6")
    box(ax, 8.6, sub_y, 3.3, 1.1, "树(src/)  %s\nmain.py → %s\nutil.py → %s" % (
        short(a["src_tree"]), short(g["blobs"]["src/main.py"]), short(a["blobs"]["src/util.py"])), fc="#fbeaea", ec=RED)
    box(ax, blobs[0][0], blob_y, blob_w, 1.0, "文件内容  %s\nREADME.md" % short(g["blobs"]["README.md"]), fc="#ffffff", ec=BLUE, fs=8.4)
    box(ax, blobs[1][0], blob_y, blob_w, 1.0, "文件内容  %s\nguide.md" % short(g["blobs"]["docs/guide.md"]), fc="#ffffff", ec=BLUE, fs=8.4)
    box(ax, blobs[2][0], blob_y, blob_w, 1.0, "文件内容  %s\nmain.py" % short(g["blobs"]["src/main.py"]), fc="#ffffff", ec=BLUE, fs=8.4)
    box(ax, blobs[3][0], blob_y, blob_w, 1.0, "文件内容  %s\nutil.py(改了)" % short(a["blobs"]["src/util.py"]), fc="#fbeaea", ec=RED, fs=8.4)
    arrow(ax, (7.6, 8.77), (6.3, 7.9), color=RED)
    arrow(ax, (4.4, 5.9), (1.6, blob_y + 0.5)); arrow(ax, (5.4, 5.9), (3.9, sub_y + 0.55))
    arrow(ax, (6.8, 5.9), (8.2, sub_y + 0.55), color=RED)
    arrow(ax, (3.9, 3.55), (4.6, blob_y + 0.5)); arrow(ax, (7.9, 3.55), (7.6, blob_y + 0.5))
    arrow(ax, (9.3, 3.55), (10.3, blob_y + 0.5), color=RED)
    ax.text(6, 0.45, "红色是新增的 4 个: 1 份文件内容, 2 张表, 1 个提交。灰色和蓝色是上一次提交用过的, 一个字节都没重写",
            ha="center", va="center", fontsize=9.5)
    axes[0].set_title("(a) 第一次提交: 表套着表, 最下面是文件内容", fontsize=10)
    axes[1].set_title("(b) 改了 src/util.py 再提交一次", fontsize=10)
    save(fig, "fig1_objects.png")


def fig2_depth():
    d = calc["tiny"]["depth"]
    xs = [r[0] for r in d]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 4.4), gridspec_kw={"width_ratios": [1.0, 1.9]})
    blobs = np.array([r[2] for r in d]); trees = np.array([r[3] for r in d]); commits = np.array([r[4] for r in d])
    a.bar(xs, blobs, color=BLUE, label="文件内容(blob), 1 个")
    a.bar(xs, trees, bottom=blobs, color=ORANGE, label="树, 路过几张表就几张")
    a.bar(xs, commits, bottom=blobs + trees, color=RED, label="提交, 1 个")
    xx = np.arange(0.5, 8.6, 0.1)
    a.plot(xx, xx + 2, color="#333333", lw=0.9, ls="--", label="虚线: 层数 + 2")
    for x, n in zip(xs, [r[1] for r in d]):
        a.text(x, n + 0.15, str(n), ha="center", va="bottom", fontsize=8.6)
    a.set_xticks(xs)
    a.set_xlabel("文件放在第几层目录下(根目录算第 1 层)")
    a.set_ylabel("改它一次, 新增几个对象")
    a.set_ylim(0, 12.2)
    a.set_title("(a) 实测: 新增个数 = 层数 + 2", fontsize=10)
    a.legend(fontsize=8.2, loc="upper left")
    a.grid(axis="y", alpha=0.25, lw=0.5)

    # (b) 根目录的表里, 第一条记录
    hx = calc["tiny"]["graph"]["root_tree_raw_hex"].split()
    raw = bytes(int(h, 16) for h in hx)
    nul = raw.index(0)
    mode, name = raw[:6].decode(), raw[7:nul].decode()
    hh = raw[nul + 1:nul + 21]
    b.set_xlim(0, 36)
    b.set_ylim(-1.5, 3.2)
    b.set_axis_off()
    x = 0.4
    segs = [(mode, 3.2, "#dbe9f5", "权限", 8.6), ("空格", 2.2, "#ffffff", "一个空格", 8.0), (name, 4.4, "#fbe7d8", "名字", 8.6),
            ("0 字节", 3.1, "#eeeeee", "分隔符", 8.0), (" ".join("%02x" % v for v in hh), 21.5, "#dff0e2", "子对象的哈希, 20 个字节", 7.2)]
    for text, w, fc, label, fs in segs:
        b.add_patch(Rectangle((x, 0.6), w, 1.5, fc=fc, ec=GRAY, lw=0.8))
        b.text(x + w / 2, 1.35, text, ha="center", va="center", fontsize=fs)
        if label:
            b.text(x + w / 2, 0.25, label, ha="center", va="top", fontsize=8.6, color=GRAY)
        x += w
    b.text(0.3, 2.85, "根目录的树对象一共 %d 个字节。第一条记录指向 README.md, 后面紧接着第二条、第三条" % calc["tiny"]["graph"]["root_tree_bytes"], fontsize=9.2, va="center")
    b.set_title("(b) 一张表就是一条条这样的记录挨着排", fontsize=10)
    save(fig, "fig2_depth.png")


def fig3_patch():
    c = calc["chain"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 4.3))
    names = ["每个版本都存全文", "补丁链", "git 散放(一个对象一个文件)", "git 打包后"]
    vals = [c["full_bytes"], c["delta_bytes"], c["git_loose_bytes"], c["git_pack_bytes"]]
    cols = [GRAY, ORANGE, BLUE, GREEN]
    ypos = np.arange(len(vals))[::-1]
    a.barh(ypos, vals, color=cols)
    a.set_xscale("log")
    a.set_yticks(ypos)
    a.set_yticklabels(names, fontsize=8.8)
    for y, v in zip(ypos, vals):
        a.text(v * 1.25, y, mb_text(v), va="center", fontsize=9)
    a.set_xlim(1e3, max(vals) * 30)
    a.set_title("(a) %s 的 %d 个版本, 四种存法各占多少(横轴是对数)" % (c["path"], c["n"]), fontsize=10)
    a.set_xlabel("字节")

    names2 = ["从第一版推到最新", "从最新版退到最旧", "只推一半", "git 直接取一版"]
    vals2 = [c["forward_last_ms"] / 1e3, c["backward_first_ms"] / 1e3, c["forward_half_ms"] / 1e3, c["git_lookup_by_rev_median_us"] / 1e6]
    cols2 = [ORANGE, ORANGE, "#e8b599", GREEN]
    ypos = np.arange(len(vals2))[::-1]
    b.barh(ypos, vals2, color=cols2)
    b.set_xscale("log")
    b.set_yticks(ypos)
    b.set_yticklabels(names2, fontsize=8.8)
    for y, v in zip(ypos, vals2):
        b.text(v * 1.3, y, ms_text(v), va="center", fontsize=9)
    b.set_xlim(1e-6, max(vals2) * 40)
    b.set_title("(b) 取一个版本要多久(横轴是对数)", fontsize=10)
    b.set_xlabel("秒")
    fig.tight_layout()
    save(fig, "fig3_patch.png")


def fig4_copy():
    c, f = calc["copy"], calc["find"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 4.3))
    names = ["每次都复制\n整个目录", "git 新增的对象\n(全部展开)", "git 新增的对象\n(盘上实占)"]
    vals = [c["copy_bytes"], c["git_bytes_uncompressed"], c["git_bytes_on_disk"]]
    xs = np.arange(3)
    a.bar(xs, vals, color=[GRAY, BLUE, GREEN])
    a.set_yscale("log")
    a.set_xticks(xs)
    a.set_xticklabels(names, fontsize=8.8)
    for x, v in zip(xs, vals):
        a.text(x, v * 1.3, mb_text(v), ha="center", fontsize=9.2)
    a.set_ylim(1e5, max(vals) * 30)
    a.set_title("(a) 主干上连着的 %d 个提交: 两种记法的量(纵轴是对数)" % c["n_commits"], fontsize=10)
    a.text(0.5, 0.96, "灰柱是绿柱的 %s 倍" % fmt(c["copy_over_git_on_disk"]), transform=a.transAxes, ha="center", va="top", fontsize=9.5, color=RED)

    names2 = ["两份都导出来, 逐个文件比\n(diff -rq)", "git diff --name-only"]
    vals2 = [f["diff_rq_ms"], f["git_diff_ms"]]
    xs = np.arange(2)
    b.bar(xs, vals2, color=[GRAY, GREEN], width=0.55)
    b.set_yscale("log")
    b.set_xticks(xs)
    b.set_xticklabels(names2, fontsize=8.8)
    for x, v in zip(xs, vals2):
        b.text(x, v * 1.25, "%.1f 毫秒" % v, ha="center", fontsize=9.2)
    b.set_ylim(1, max(vals2) * 20)
    b.set_title("(b) %s 和 %s 之间改了 %d 个文件, 找出来要多久(纵轴是对数)" % (f["tag_a"], f["tag_b"], f["git_changed_files"]), fontsize=10)
    fig.tight_layout()
    save(fig, "fig4_copy.png")


def fig5_real():
    o, t, pc = calc["objects"], calc["trees"], calc["per_commit"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.6, 4.3), gridspec_kw={"width_ratios": [1.0, 1.15, 1.25]})
    bt = o["by_type"]
    kinds = ["commit", "tree", "blob", "tag"]
    names = {"commit": "提交", "tree": "树", "blob": "文件内容", "tag": "标签"}
    xs = np.arange(len(kinds))
    a.bar(xs, [bt.get(k, 0) for k in kinds], color=[RED, ORANGE, BLUE, PURP])
    a.set_xticks(xs)
    a.set_xticklabels([names[k] for k in kinds])
    for x, k in zip(xs, kinds):
        a.text(x, bt.get(k, 0) * 1.03, fmt(bt.get(k, 0)), ha="center", fontsize=8.8)
    a.set_ylim(0, max(bt.values()) * 2.3)
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v)))
    a.set_title("(a) %s 个对象, 按类型" % fmt(o["total"]), fontsize=10)
    a.text(0.5, 0.97, "树里的条目共 %s 条\n指向 %s 份不同的内容\n平均每份被 %s 条指向" % (
        fmt(t["entries"]), fmt(t["unique_blobs"]), fmt(t["reuse"])), transform=a.transAxes, ha="center", va="top", fontsize=8.8, linespacing=1.5)

    xs = np.arange(len(kinds) + 1)
    un = [o["uncompressed"]] + [o["uncompressed_by_type"].get(k, 0) for k in kinds]
    dk = [o["on_disk"]] + [o["on_disk_by_type"].get(k, 0) for k in kinds]
    w = 0.38
    b.bar(xs - w / 2, un, w, color="#c9c9c9", label="全部展开")
    b.bar(xs + w / 2, dk, w, color=GREEN, label="盘上实占")
    b.set_xticks(xs)
    b.set_xticklabels(["合计"] + [names[k] for k in kinds])
    b.set_yscale("log")
    b.set_ylim(1e5, max(un) * 14)
    for x, v, v2 in zip(xs, un, dk):
        # 标签那一组只有一个对象, 两种数都小得画不出来, 标在图外面反而会跑到标题底下
        if v >= 1e5:
            b.text(x - w / 2, v * 1.3, mb_text(v), ha="center", fontsize=8.2)
        if v2 >= 1e5:
            b.text(x + w / 2, v2 * 1.3, mb_text(v2), ha="center", fontsize=8.2)
    b.text(xs[-1], 1.6e5, "标签只有 1 个\n对象, 画不出来", ha="center", va="bottom", fontsize=8.0, color=GRAY)
    b.legend(fontsize=8.4, loc="upper right")
    b.set_title("(b) 全部展开 %.0f MB, 盘上 %.0f MB, %.1f 倍(纵轴是对数)" % (
        o["uncompressed"] / 1e6, o["on_disk"] / 1e6, o["ratio"]), fontsize=10)

    h = pc["hist"]
    ks = sorted(int(k) for k in h)
    n = sum(h.values())
    cum = np.cumsum([h[str(k)] for k in ks]) / n * 100
    c.step(ks, cum, where="post", color=BLUE, lw=1.4)
    c.axvline(pc["total_median"], color=RED, lw=0.9, ls="--")
    c.text(pc["total_median"] + 1, 18, "中位数 %d" % pc["total_median"], color=RED, fontsize=9)
    c.axvline(pc["total_p90"], color=RED, lw=0.9, ls="--")
    c.text(pc["total_p90"] + 1, 45, "90%% 的提交不超过 %d" % pc["total_p90"], color=RED, fontsize=9)
    c.set_xlabel("一个提交带来多少个新对象(横轴截到 60)")
    c.set_ylabel("不超过这么多的提交占百分之几")
    c.set_ylim(0, 103)
    c.set_title("(c) 抽样 %s 个提交, 每个带来多少新对象" % fmt(pc["n_sampled"]), fontsize=10)
    c.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    save(fig, "fig5_real.png")


def fig6_chain():
    c = calc["tiny"]["chain"]
    n = c["n"]
    fig, ax = plt.subplots(figsize=(13.4, 3.9))
    ax.set_xlim(-1.9, n - 0.3)
    ax.set_ylim(-0.9, 3.7)
    ax.set_axis_off()
    for i in range(n):
        changed = c["new"][i] != c["old"][i]
        for y, shas in ((2.3, c["old"]), (0.5, c["new"])):
            box(ax, i, y, 0.9, 1.05, "c%02d\n%s" % (i + 1, short(shas[i], 6)), fc="#fbeaea" if changed and y == 0.5 else "#f6f6f6",
                ec=RED if changed and y == 0.5 else GRAY, fs=7.4)
            if i:
                arrow(ax, (i - 0.45, y), (i - 0.55, y), color=GRAY, lw=0.8)
        ax.plot([i, i], [1.76, 1.04], color=RED if changed else GREEN, lw=0.9, ls=":")
    ax.text(-1.85, 2.3, "改之前", ha="left", va="center", fontsize=9)
    ax.text(-1.85, 0.5, "改之后", ha="left", va="center", fontsize=9)
    ax.text(c["changed_from"], 3.35, "第 %d 个: 说明改了" % (c["changed_from"] + 1), ha="center", fontsize=9.2, color=RED)
    ax.text(n / 2 - 1, -0.6, "每个箭头指向它的 parent。红框是哈希变了的提交, 一共 %d 个; 最新的那棵树没变, 还是 %s" % (
        c["n_changed"], short(c["tip_tree_old"])), ha="center", fontsize=9.4)
    save(fig, "fig6_chain.png")


def fig7_status():
    s = calc["status"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})
    a.set_xlim(0, 31.5)
    a.set_ylim(-1.7, 3.7)
    a.set_axis_off()
    parts = s["ls_files"][0].split("\t")
    mode, sha, stage = parts[0].split()
    segs = [(mode, 3.4, "#dbe9f5", "权限", 8.6), (sha, 19.6, "#dff0e2", "文件内容的哈希, 40 位", 8.4), (stage, 1.9, "#eeeeee", "暂存编号", 8.6),
            (parts[1], 5.0, "#fbe7d8", "路径", 8.6)]
    x = 0.4
    for text, w, fc, label, fs in segs:
        a.add_patch(Rectangle((x, 0.7), w, 1.4, fc=fc, ec=GRAY, lw=0.8))
        a.text(x + w / 2, 1.4, text, ha="center", va="center", fontsize=fs)
        a.text(x + w / 2, 0.4, label, ha="center", va="top", fontsize=8.4, color=GRAY)
        x += w + 0.4
    tree = s["ls_tree"][0]
    a.text(0.4, 3.25, "暂存区里的一条(git ls-files --stage):", fontsize=8.8, va="center", color=GRAY)
    a.text(0.4, 2.55, s["ls_files"][0].replace("\t", "   "), fontsize=9.2, va="center", family="monospace")
    a.text(0.4, -0.45, "提交之后, 树里对应的一行(git ls-tree -r HEAD):", fontsize=8.8, va="center", color=GREEN)
    a.text(0.4, -1.05, tree.replace("\t", "   "), fontsize=9.2, va="center", color=GREEN, family="monospace")
    a.text(25.6, -1.05, "哈希是同一个", fontsize=9.2, va="center", color=GREEN)
    a.set_title("(a) git ls-files --stage 和 git ls-tree: 暂存区里的路径 → 哈希, 原样搬进树里", fontsize=10)

    names = ["git add -A\n(空仓库, 每个文件都算哈希)", "git status\n什么都没改", "git status\n改了一个文件",
             "git status\n改了所有文件的修改时间之后", "紧接着再 git status 一次"]
    vals = [s["add_s"], s["clean_ms"] / 1e3, s["one_file_ms"] / 1e3, s["touch_s"], s["after_touch_ms"] / 1e3]
    cols = [BLUE, GREEN, GREEN, ORANGE, GREEN]
    ypos = np.arange(len(vals))[::-1]
    b.barh(ypos, vals, color=cols)
    b.set_xscale("log")
    b.set_yticks(ypos)
    b.set_yticklabels(names, fontsize=8.6)
    for y, v in zip(ypos, vals):
        b.text(v * 1.3, y, ms_text(v), va="center", fontsize=9)
    b.set_xlim(3e-3, max(vals) * 30)
    b.set_title("(b) %s 个文件, %s: 各要多久(横轴是对数)" % (fmt(s["files"]), mb_text(s["bytes"])), fontsize=10)
    b.set_xlabel("秒")
    fig.tight_layout()
    save(fig, "fig7_status.png")


if __name__ == "__main__":
    fig1_objects()
    fig2_depth()
    fig3_patch()
    fig4_copy()
    fig5_real()
    fig6_chain()
    fig7_status()
