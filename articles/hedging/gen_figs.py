#!/usr/bin/env python3
"""对冲一篇的图。数字全部来自 bench/calc_summary.json 和 bench/series.json(calc.py 写出),这里不另算。

fig1_payoff.png   同一个组合的三种做法:不对冲、卖 11 张股指期货、买看跌期权
fig2_delta.png    delta 对冲的模拟:调仓越多误差越小,但换手越大,加上交易成本有个最合适的频率
fig3_basis.png    真实基差:30 个 IF 季月合约的基差怎么收敛;每次换月新旧合约差多少
fig4_cross.png    真实对冲效果:拿 IF 去对 ETF 和个股,散点散到什么程度

运行(在 WZU_V100 上):~/anaconda3/bin/python gen_figs.py -> ./images/
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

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
s = json.load(open(os.path.join(HERE, "bench", "series.json")))
NAMES = {"1": "建仓后不动", "6": "每月一次", "21": "每 6 天", "63": "每 2 天", "126": "每天", "252": "每天 2 次", "504": "每天 4 次"}


SCALE = 1.0


def fs(x):
    """图越窄,字要越大:正文栏只有约 690 像素宽,图里的字缩下来至少要 8 像素。"""
    return x * SCALE


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def fig1():
    ex, cv, n = c["index_futures"], c["index_futures"]["contract_value"], c["index_futures"]["contracts"]
    V, beta, mult, idx = ex["portfolio"], ex["beta"], ex["multiplier"], ex["index"]
    prem = c["put_and_fx"]["put"]["premium_cny"] / 1e4
    r = np.linspace(-0.20, 0.20, 401)
    unh = beta * r * V / 1e4
    fut = unh - r * n * idx * mult / 1e4
    put = unh + np.maximum(-beta * r * V, 0.0) / 1e4 - prem
    fig, a = plt.subplots(figsize=(7.8, 4.6))
    a.axhline(0, color="#222222", lw=0.7)
    a.axvline(0, color="#222222", lw=0.7)
    a.plot(r * 100, unh, color=RED, lw=2.0, label="不对冲")
    a.plot(r * 100, fut, color=BLUE, lw=2.0, label="卖出 %d 张 IF(取整后)" % n)
    a.plot(r * 100, put, color=GREEN, lw=2.0, label="买 3 个月平值看跌期权,保额 1300 万")
    for y, col in ((unh, RED), (fut, BLUE), (put, GREEN)):
        i = int(np.argmin(np.abs(r + 0.10)))
        a.plot([-10], [y[i]], "o", color=col, ms=6, zorder=5)
    i = int(np.argmin(np.abs(r + 0.10)))
    a.annotate("指数跌 10%%:亏 %.0f 万" % -unh[i], xy=(-10, unh[i]), xytext=(-4, -150), fontsize=fs(9), color=RED,
               arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    a.annotate("期货那一腿赚 %.1f 万,补回来" % (fut[i] - unh[i]), xy=(-10, fut[i]), xytext=(-19.5, 95), fontsize=fs(9), color=BLUE,
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    a.annotate("跌了只亏权利金 %.1f 万" % prem, xy=(-10, put[i]), xytext=(-19.5, -215), fontsize=fs(9), color=GREEN,
               arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.7))
    a.annotate("涨了照样赚,只少一份权利金", xy=(12, put[int(np.argmin(np.abs(r - 0.12)))]), xytext=(3, 250), fontsize=fs(9),
               color=GREEN, arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.7))
    a.set_xlabel("三个月后指数的涨跌幅(%)")
    a.set_ylabel("1000 万股票组合的盈亏(万元)")
    a.set_xlim(-20, 20)
    a.legend(loc="upper left", fontsize=fs(9))
    a.set_title("假设组合跟着指数走(beta 1.3),不计保证金、基差和手续费;期权权利金按波动率 20%、利率 2% 算", fontsize=fs(9.2))
    save(fig, "fig1_payoff.png")


def fig2():
    h = c["delta_hedge"]
    rows = h["rows"]
    N = np.array([x["rebalances"] for x in rows], float)
    sd = np.array([x["err_std"] for x in rows])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.8))
    a.loglog(N, sd, "o-", color=BLUE, lw=1.8, ms=6)
    ref = sd[-1] * np.sqrt(N[-1]) / np.sqrt(N)
    a.loglog(N, ref, "--", color=GRAY, lw=1.0)
    a.text(600, 150, "虚线斜率 -1/2\n调仓次数乘 4,误差才减半", fontsize=fs(8.8), color=GRAY, ha="right", va="center", linespacing=1.5)
    a.axhline(h["unhedged_payoff_std"], ls=":", color=RED, lw=1.2)
    a.text(1.05, h["unhedged_payoff_std"] * 1.06, "完全不对冲:%.0f 美元" % h["unhedged_payoff_std"], fontsize=fs(8.8), color=RED)
    for x, y in zip(N, sd):
        a.annotate("%.0f" % y, (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=fs(8.6), color=BLUE)
    a.set_xticks(N)
    a.set_xticklabels([str(int(x)) for x in N], fontsize=fs(8.6))
    a.set_xlim(0.8, 650)
    a.set_ylim(9, 900)
    a.set_xlabel("半年里的调仓次数")
    a.set_ylabel("到期时对冲误差的标准差(美元)")
    a.set_title("(a) 调得越勤,误差越小:10 万条股价路径,卖 1 张看涨期权", fontsize=fs(10))
    colors = {0.03: GREEN, 0.1: ORANGE, 0.3: PURP}
    for cost in c["delta_cost"]:
        rate = cost["rate_pct"]
        tot = sd + rate / 100 * np.array([x["turnover_mean"] for x in rows])
        col = colors[rate]
        b.semilogx(N, tot, "o-", color=col, lw=1.6, ms=5, label="每笔交易成本 %.2f%%" % rate)
        j = int(np.argmin(tot))
        b.plot([N[j]], [tot[j]], "*", color=col, ms=15, zorder=5)
        off, ha, va = {0.03: ((-6, -10), "right", "top"), 0.1: ((0, 13), "center", "baseline"),
                       0.3: ((0, 12), "center", "baseline")}[rate]
        b.annotate("最少:%.0f 美元" % tot[j], (N[j], tot[j]), xytext=off, textcoords="offset points", ha=ha,
                   fontsize=fs(8.6), color=col, va=va)
    b.set_xticks(N)
    b.set_xticklabels([str(int(x)) for x in N], fontsize=fs(8.6))
    b.set_xlim(0.8, 650)
    b.set_ylim(0, 290)
    b.set_xlabel("半年里的调仓次数")
    b.set_ylabel("误差标准差 + 交易成本(美元)")
    b.set_title("(b) 算上交易成本,总代价有个最低点", fontsize=fs(10))
    b.legend(fontsize=fs(8.8), loc="upper right")
    fig.suptitle("参数取 Black(1975) 表 1 的一格:股价 40,行权价 40,波动率 30%,利率 5%,半年", fontsize=fs(9.6), y=1.0)
    save(fig, "fig2_delta.png")


def fig3():
    paths = s["basis_paths"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.9), gridspec_kw={"width_ratios": [1.25, 1]})
    for sym, pts in paths.items():
        hot = sym in ("IF2106", "IF2303")
        a.plot([p[0] for p in pts], [p[1] for p in pts], color=RED if hot and sym == "IF2106" else (GREEN if hot else GRAY),
               lw=1.3 if hot else 0.6, alpha=0.95 if hot else 0.45)
    a.axhline(0, color="#222222", lw=0.8)
    a.text(78, -2.35, "零线以上:期货比指数便宜(贴水)", fontsize=fs(8.6), color=GRAY, ha="left")
    a.text(78, -3.25, "零线以下:期货比指数贵(升水)", fontsize=fs(8.6), color=GRAY, ha="left")
    a.annotate("IF2106\n2021 年 6 月到期", xy=(104, 2.5), xytext=(96, 5.3), fontsize=fs(8.4), color=RED, ha="center", va="center",
               arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    a.text(160, -2.45, "IF2303\n2023 年 3 月到期", fontsize=fs(8.4), color=GREEN, ha="left", va="center", linespacing=1.5)
    a.set_xlim(165, -3)
    a.set_ylim(-4.2, 6.0)
    a.set_xlabel("距到期的交易日数(从左往右越来越近)")
    a.set_ylabel("基差(%):指数收盘价 - 合约收盘价")
    a.set_title("(a) 30 个季月合约,基差越靠近到期越贴着零", fontsize=fs(10))
    rolls = s["rolls"]
    dates = [datetime.strptime(x["date"], "%Y-%m-%d") for x in rolls]
    vals = [x["spread_pct"] for x in rolls]
    ycol = {2023: GRAY, 2024: LIGHT, 2025: ORANGE, 2026: RED}
    for d, v in zip(dates, vals):
        b.bar(d, v, width=12, color=ycol[d.year], edgecolor=GRAY if d.year == 2024 else "none", lw=0.5)
    sums = c["roll_spreads"]["by_year"]
    for y, x in ((2023, datetime(2023, 7, 1)), (2024, datetime(2024, 7, 1)), (2025, datetime(2025, 7, 15)), (2026, datetime(2026, 8, 1))):
        b.text(x, 2.55, "%d 年\n合计 %.1f%%" % (y, sums[str(y)]["sum"]), ha="center", va="top", fontsize=fs(8.6), color="#222222")
    b.axhline(0, color="#222222", lw=0.8)
    b.set_ylim(-0.8, 2.7)
    b.xaxis.set_major_locator(mdates.YearLocator(month=1, day=1))
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    b.set_ylabel("换月价差(%):旧合约 - 新合约")
    b.set_title("(b) 每次换月,新合约比旧合约便宜多少", fontsize=fs(10))
    fig.suptitle("数据:新浪财经的 IF 合约与沪深300 指数日线(2019-06 到 2026-12)", fontsize=fs(9.6), y=1.0)
    save(fig, "fig3_basis.png")


def fig4():
    held = {x["date"]: x["r_f"] for x in s["held"]}
    order = ["沪深300ETF", "招商银行", "中国平安", "贵州茅台", "宁德时代"]
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    for ax, label, col in ((a, "沪深300ETF", BLUE), (b, "招商银行", ORANGE)):
        dates = sorted(k for k in held if k in s["assets"][label])
        x = np.array([held[k] for k in dates]) * 100
        y = np.array([s["assets"][label][k] for k in dates]) * 100
        f = c["cross_hedge"]["assets"]
        fit = next(v["full"] for v in f.values() if v["label"] == label)
        ax.scatter(x, y, s=4, color=col, alpha=0.35, edgecolors="none")
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, (fit["alpha"] + fit["beta"] * xs / 100) * 100, color=RED, lw=1.4)
        ax.axhline(0, color="#222222", lw=0.6)
        ax.axvline(0, color="#222222", lw=0.6)
        lim = max(np.abs(x).max(), np.abs(y).max()) * 1.04
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("IF 主力合约当天涨跌(%)")
        ax.set_ylabel("%s 当天涨跌(%%)" % label)
        ax.text(0.04, 0.95, "R$^2$ = %.2f,beta = %.2f\n%d 个交易日" % (fit["r2"], fit["beta"], fit["n"]), transform=ax.transAxes,
                va="top", fontsize=fs(9.2))
    a.set_title("(a) ETF:点贴着一条线", fontsize=fs(10))
    b.set_title("(b) 招商银行:点散成一团", fontsize=fs(10))
    hz = c["cross_hedge"]["horizons"]
    labels = ["指数", "沪深300ETF", "招商银行", "中国平安", "贵州茅台", "宁德时代"]
    xs = np.arange(len(labels))
    d.bar(xs - 0.2, [hz["1d"][k]["r2"] for k in labels], width=0.38, color=BLUE, label="按 1 天算")
    d.bar(xs + 0.2, [hz["5d"][k]["r2"] for k in labels], width=0.38, color=LIGHT, edgecolor=BLUE, lw=0.8, label="按 5 天算")
    for i, k in enumerate(labels):
        d.text(i - 0.2, hz["1d"][k]["r2"] + 0.012, "%.2f" % hz["1d"][k]["r2"], ha="center", fontsize=fs(8.2))
        d.text(i + 0.2, hz["5d"][k]["r2"] + 0.012, "%.2f" % hz["5d"][k]["r2"], ha="center", fontsize=fs(8.2))
    d.set_xticks(xs)
    d.set_xticklabels(labels, fontsize=fs(8.8), rotation=20, ha="right")
    d.set_ylim(0, 1.12)
    d.set_ylabel("对冲后少掉的方差比例(R$^2$)")
    d.set_title("(c) 同一个 IF,对不同东西的效果", fontsize=fs(10))
    d.legend(fontsize=fs(8.6), loc="upper right")
    fig.suptitle("2023-01 到 2026-12 的日收益:回归斜率就是最小方差对冲比率", fontsize=fs(9.6), y=1.0)
    save(fig, "fig4_cross.png")


if __name__ == "__main__":
    for scale, fn in ((1.0, fig1), (1.2, fig2), (1.18, fig3), (1.15, fig4)):
        SCALE = scale
        with plt.rc_context({"font.size": fs(9.5), "legend.fontsize": fs(9)}):
            fn()
