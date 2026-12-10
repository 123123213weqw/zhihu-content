#!/usr/bin/env python3
"""「对冲是怎么做的」一文的全部数字,article.md 里每个算出来的数都从这里来。

六块:
1. 股指期货算例:1000 万元组合,beta 1.3,指数 3900 点,IF 乘数 300。
2. Black(1975) 表 1 的复算:行权价 40、年波动率 30%、利率 5%、半年,股价 36/40/44 三个格子。
3. delta 对冲的蒙特卡洛:同一批股价路径,调仓次数从 1 到 504,期末误差和换手。
4. 真实基差:2019 年 6 月以来到期的每个 IF 季月合约,基差(指数收盘 - 合约收盘)随到期日怎么收敛。
5. 真实对冲效果:2023 年以来,一直拿着 IF 主力合约,去对指数、沪深300ETF 和四只个股,能对掉多少波动;\n   换月时新旧合约的价差。
6. 买看跌期权护盘的权利金,以及一个锁汇算例。

乘数、日期、案例金额这些抄来的数放 bench/official.json,每条带出处。
真实行情在 bench/data/,由 fetch_data.py 从新浪财经接口下载。

用法(在 WZU_V100 上):~/anaconda3/bin/python calc.py [--paths 100000]
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "bench", "data")
rng = np.random.default_rng(20261210)
ASSETS = [("etf_510300", "沪深300ETF"), ("stock_600036", "招商银行"), ("stock_601318", "中国平安"),
          ("stock_600519", "贵州茅台"), ("stock_300750", "宁德时代")]

try:
    from scipy.special import ndtr as ncdf
except ImportError:  # 没有 scipy 时逐元素用 math.erf 算,慢但结果一样
    _erf = np.frompyfunc(math.erf, 1, 1)

    def ncdf(x):
        return 0.5 * (1.0 + _erf(np.asarray(x, float) / math.sqrt(2.0)).astype(float))


def load_official():
    with open(os.path.join(HERE, "bench", "official.json"), encoding="utf-8") as f:
        return json.load(f)


def rows(name):
    with open(os.path.join(DATA, name + ".csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bs_call(S, K, sigma, r, T):
    """欧式看涨期权的价格和 delta。Black 和 Scholes(1973)第 644 页式 13、第 645 页式 14。"""
    S = np.asarray(S, dtype=float)
    sq = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / sq
    d2 = d1 - sq
    return S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2), ncdf(d1)


def bs_put(S, K, sigma, r, T):
    """欧式看跌期权,由 put-call parity 从 bs_call 推出来。"""
    S = np.asarray(S, dtype=float)
    call, delta_call = bs_call(S, K, sigma, r, T)
    return call + K * math.exp(-r * T) - S, delta_call - 1.0


def ols(y, x):
    """一元回归 y = a + b·x。r2 就是对冲后方差少掉的比例(Ederington 1979 的定义)。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    b = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())
    a = float(ym - b * xm)
    resid = y - a - b * x
    return {"n": int(len(x)), "alpha": a, "beta": b, "r2": float(1 - resid.var() / y.var()),
            "y_sd_daily": float(y.std(ddof=1)), "resid_sd_daily": float(resid.std(ddof=1))}


# ---------- 1. 股指期货算例 ----------
def index_futures(off):
    o = off["example"]
    V, beta, idx = o["portfolio"], o["beta"], o["index"]
    mult = off["cffex"]["IF"]["multiplier"]
    cv = idx * mult
    n_exact = beta * V / cv
    n = int(round(n_exact))
    rows_ = []
    for chg in o["index_moves"]:
        stock = beta * chg * V
        fut = -chg * n * cv
        rows_.append({"index_chg_pct": chg * 100, "stock_pnl": stock, "futures_pnl": fut, "net": stock + fut,
                      "futures_pnl_if_12": -chg * 12 * cv, "net_if_12": stock - chg * 12 * cv})
    # 取整漏掉的那部分敞口,验证它正好等于净盈亏
    unrounded = (n_exact - n) * cv
    for row in rows_:
        assert abs(row["net"] - row["index_chg_pct"] / 100 * unrounded) < 1e-6 * max(abs(row["net"]), 1.0)
    return {
        "portfolio": V, "beta": beta, "index": idx, "multiplier": mult, "contract_value": cv,
        "contracts_exact": n_exact, "contracts": n, "hedge_notional": n * cv,
        "hedged_fraction_of_beta_exposure": n / n_exact,
        "margin_at_min_pct": n * cv * off["cffex"]["IF"]["min_margin_pct"] / 100,
        "contracts_if_index_5000_beta_1.0": round(1.0 * V / (5000 * mult), 4),
        "rows": rows_,
    }


# ---------- 2. Black(1975) 表 1 ----------
def black_table(off):
    cells, worst = {}, 0.0
    for stock, maturities in off["black1975"]["table1"].items():
        if stock.startswith("_"):
            continue
        for years, (price, delta) in maturities.items():
            mine, d = bs_call(float(stock), 40.0, 0.30, 0.05, float(years))
            worst = max(worst, abs(float(mine) - price), abs(float(d) - delta))
            cells[f"S{stock}_T{years}"] = {"paper": [price, delta], "calc": [round(float(mine), 4), round(float(d), 4)]}
    return {"cells": cells, "n_cells": len(cells), "max_abs_diff_after_rounding": round(worst, 6),
            "all_match_2dp": all(abs(c["calc"][0] - c["paper"][0]) < 0.0051 and abs(c["calc"][1] - c["paper"][1]) < 0.0051
                                 for c in cells.values())}


# ---------- 3. delta 对冲 ----------
def delta_example():
    """卖出 1 张看涨期权(100 股),按 delta 买股票后,股价瞬间跳 2 元发生什么。"""
    S0 = K = 40.0
    sigma, r, T = 0.30, 0.05, 0.5
    c0, d0 = bs_call(S0, K, sigma, r, T)
    c0, d0 = float(c0), float(d0)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    gamma = math.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi) / (S0 * sigma * math.sqrt(T))
    table = []
    for S in (36, 38, 40, 42, 44):
        price, delta = bs_call(S, K, sigma, r, T)
        table.append({"S": S, "price": round(float(price), 4), "delta": round(float(delta), 4)})
    moves = []
    for S in (38, 42):
        c = float(bs_call(S, K, sigma, r, T)[0])
        opt = -(c - c0) * 100          # 卖出期权,期权涨价是亏
        stock = d0 * (S - S0) * 100
        moves.append({"S": S, "option_pnl": opt, "stock_pnl": stock, "net": opt + stock,
                      "half_gamma_ds2": -0.5 * gamma * (S - S0) ** 2 * 100})
    return {"S0": S0, "K": K, "sigma": sigma, "r": r, "T": T, "premium": c0, "premium_per_contract": c0 * 100,
            "delta0": d0, "shares0": d0 * 100, "gamma0": gamma, "table": table, "moves": moves}


def delta_hedge(paths, rebalances):
    """同一批路径(几何布朗运动)上,按 Black-Scholes 的 delta 调仓 N 次,到期时的对冲误差。

    期限半年切成 504 段(每个交易日两段),N 是区间数:在每段开头调一次仓,到期日不调。
    误差 = 到期时手里(股票 + 现金)的价值 - 需要赔付的期权价值,单位美元,1 张合约 = 100 股。
    """
    S0 = K = 40.0
    sigma, r, T = 0.30, 0.05, 0.5
    per, fine = 100, 504
    c0, d0 = bs_call(S0, K, sigma, r, T)
    c0, d0 = float(c0), float(d0)
    dt_f = T / fine
    z = rng.standard_normal((paths, fine))
    log_s = np.cumsum((r - 0.5 * sigma ** 2) * dt_f + sigma * math.sqrt(dt_f) * z, axis=1)
    del z
    s_t = S0 * np.exp(log_s[:, -1])
    payoff = np.maximum(s_t - K, 0.0) * per

    out = []
    for N in rebalances:
        step = fine // N
        assert step * N == fine
        s = S0 * np.exp(log_s[:, step - 1::step])          # 每段末尾的股价,最后一列是到期日
        dt = T / N
        cash = np.full(paths, c0) - d0 * S0
        d_prev = d0
        turnover = np.zeros(paths)
        for i in range(1, N):                              # 第 i 段开头(= 第 i-1 段末尾)调仓
            s_i = s[:, i - 1]
            d_i = bs_call(s_i, K, sigma, r, T - i * dt)[1]
            cash = cash * math.exp(r * dt) - (d_i - d_prev) * s_i
            turnover += np.abs(d_i - d_prev) * s_i
            d_prev = d_i
        port = (cash * math.exp(r * dt) + d_prev * s_t) * per
        err = port - payoff
        out.append({"rebalances": N, "interval_days": 126.0 / N,
                    "err_mean": float(err.mean()), "err_std": float(err.std(ddof=1)),
                    "err_p5": float(np.percentile(err, 5)), "err_p95": float(np.percentile(err, 95)),
                    "turnover_mean": float(turnover.mean() * per)})
    return {"premium_per_contract": c0 * per, "S0": S0, "sigma": sigma, "r": r, "T": T, "paths": paths,
            "fine_steps": fine, "unhedged_payoff_std": float(payoff.std(ddof=1)),
            "unhedged_payoff_mean": float(payoff.mean()), "rows": out}


def delta_cost(dh, rates):
    """总代价 = 误差标准差 + 成本率 × 平均换手。每个成本率下挑一个总代价最小的调仓次数。"""
    out = []
    for rate in rates:
        tot = [(row["err_std"] + rate * row["turnover_mean"], row["rebalances"]) for row in dh["rows"]]
        best = min(tot)
        out.append({"rate_pct": rate * 100, "best_rebalances": best[1], "best_total": round(best[0], 2),
                    "total": {str(row["rebalances"]): round(row["err_std"] + rate * row["turnover_mean"], 2)
                              for row in dh["rows"]}})
    return out


# ---------- 4. 真实基差 ----------
def load_market(start="2023-01-01"):
    index = {r["date"]: float(r["close"]) for r in rows("index_000300")}
    main = [(r["date"], float(r["close"])) for r in rows("if_main")]
    contracts = {}
    for p in sorted(glob.glob(os.path.join(DATA, "if_IF*.csv"))):
        sym = os.path.basename(p)[len("if_"):-4]
        contracts[sym] = {r["date"]: (float(r["close"]), float(r["hold"])) for r in rows("if_" + sym)}
    assets = {}
    for name, _ in ASSETS:
        r = rows(name)
        if "prevclose" in r[0]:
            # 个股的 close 是不复权价,只有除权除息日那几行带 prevclose(交易所的参考价):
            # 那天用 close / prevclose - 1,其余日子用前后两天的 close
            series = {}
            for i in range(1, len(r)):
                base = r[i]["prevclose"] if r[i]["prevclose"] not in ("", "nan") else r[i - 1]["close"]
                series[r[i]["date"]] = float(r[i]["close"]) / float(base) - 1.0
            assets[name] = series
        else:
            assets[name] = {r[i]["date"]: float(r[i]["close"]) / float(r[i - 1]["close"]) - 1.0 for i in range(1, len(r))}
    return index, main, contracts, assets, start


def main_contract(market, start="2023-01-01"):
    """每天的主力合约是哪只:收盘价和主力连续合约相同的那几只里,持仓最大的那只。"""
    index, main, contracts, _, _ = market
    by_date = {}
    for date, close in main:
        if date < start:
            continue
        hit = [sym for sym, d in contracts.items() if date in d and abs(d[date][0] - close) < 1e-6]
        if hit:
            by_date[date] = max(hit, key=lambda sym: contracts[sym][date][1])
    return by_date


def held_returns(market, pick):
    """按 pick(每天选哪只合约)一直拿着的日收益序列。换合约那天的收益用新合约自己的当日收益,
    相当于前一天收盘时换仓。"""
    index, _, contracts, _, _ = market
    by_date = pick(market)
    dates = sorted(by_date)
    out, unmatched = [], 0
    for a, b in zip(dates, dates[1:]):
        ca, cb = by_date[a], by_date[b]
        if cb not in contracts or a not in contracts[cb]:
            unmatched += 1
            continue
        out.append({"date": b, "r_f": contracts[cb][b][0] / contracts[cb][a][0] - 1.0,
                    "r_s": index[b] / index[a] - 1.0, "roll": int(ca != cb),
                    "basis_pct": (index[b] - contracts[cb][b][0]) / index[b] * 100})
    return {"dates": dates, "rows": out, "by_date": by_date,
            "rolls": sum(r["roll"] for r in out), "unmatched": unmatched,
            "first": out[0]["date"], "last": out[-1]["date"], "n": len(out)}


def near_month(market, start="2023-01-01"):
    """对照用:每天选离到期最近、还在交易的那只(近月合约)。"""
    _, _, contracts, _, _ = market
    expiry = {sym: sorted(d)[-1] for sym, d in contracts.items()}
    dates = sorted(d for d, _ in market[1] if d >= start)
    return {d: min((s for s in contracts if d in contracts[s]), key=lambda s: expiry[s]) for d in dates}


def roll_spreads(held, market):
    """每次换月:切换前最后一个交易日,旧合约收盘价 - 新合约收盘价,占指数的百分比。
    空头对冲者换月,是在更低的价位重新卖出。"""
    index, _, contracts, _, _ = market
    by_date = held["by_date"]
    rows = held["rows"]
    out = []
    seq = [by_date[r["date"]] for r in rows]
    run = [1] * len(seq)                             # run[i]: 从第 i 天起同一只合约连续做主力的天数
    for i in range(len(seq) - 2, -1, -1):
        run[i] = run[i + 1] + 1 if seq[i] == seq[i + 1] else 1
    for i, r in enumerate(rows):
        if not r["roll"]:
            continue
        a, d = rows[i - 1]["date"], r["date"]      # a: 旧合约还是主力的最后一天,新旧都在交易
        old, new = by_date[a], by_date[d]
        if a not in contracts[new] or run[i] < 5:
            continue                                 # 新合约没挂出来,或只是持仓接近时来回跳了一两天,不算换月
        out.append({"date": d, "measured": a, "old": old, "new": new,
                    "spread_pct": (contracts[old][a][0] - contracts[new][a][0]) / index[a] * 100,
                    "new_basis_pct": (index[a] - contracts[new][a][0]) / index[a] * 100,
                    "old_basis_pct": (index[a] - contracts[old][a][0]) / index[a] * 100})
    v = np.array([o["spread_pct"] for o in out])
    by_year = {}
    for o in out:
        by_year.setdefault(o["date"][:4], []).append(o["spread_pct"])
    return {"n": len(out), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()),
            "max": float(v.max()),
            "by_year": {y: {"mean": float(np.mean(x)), "n": len(x), "sum": float(np.sum(x))}
                        for y, x in sorted(by_year.items())}, "rows": out}


def basis_life(market):
    """每个到期的季月合约:基差(指数收盘 - 合约收盘,占指数的百分比)随'距到期的交易日数'怎么变。"""
    index, _, contracts, _, _ = market
    last_date = max(index)
    paths, per_contract = {}, []
    for sym in sorted(contracts):
        if sym[4:6] not in ("03", "06", "09", "12") or len(contracts[sym]) < 150:
            continue
        dates = sorted(contracts[sym])
        if dates[-1] >= last_date:          # 还没到期的不算
            continue
        pts = [(len(dates) - 1 - i, (index[d] - contracts[sym][d][0]) / index[d] * 100)
               for i, d in enumerate(dates) if d in index]
        paths[sym] = pts
        at = dict(pts)
        per_contract.append({
            "contract": sym, "year": int("20" + sym[2:4]), "expire": dates[-1], "days_listed": len(dates),
            "basis_at_listing": pts[0][1],
            **{f"basis_{k}d": at.get(k) for k in (120, 60, 20, 5, 0)},
            "basis_min": min(p[1] for p in pts), "basis_max": max(p[1] for p in pts),
        })
    stats = {}
    for k in (120, 60, 20, 5, 0):
        v = np.array([c[f"basis_{k}d"] for c in per_contract if c[f"basis_{k}d"] is not None])
        stats[f"basis_{k}d"] = {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                                "min": float(v.min()), "max": float(v.max()),
                                "min_contract": min(per_contract, key=lambda c: c[f"basis_{k}d"])["contract"],
                                "max_contract": max(per_contract, key=lambda c: c[f"basis_{k}d"])["contract"]}
    by_year = {}
    for c in per_contract:
        by_year.setdefault(c["year"], []).append(c["basis_60d"])
    return {"n_contracts": len(per_contract), "first_contract": per_contract[0]["contract"],
            "last_contract": per_contract[-1]["contract"], "stats": stats,
            "by_year_60d": {str(y): {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}
                            for y, v in sorted(by_year.items())},
            "per_contract": per_contract, "_paths": paths}


def cross_hedge(market, held, held_near):
    """拿 IF 去对指数、ETF 和个股:全样本、分年、样本外;再按 1/5/21 天不重叠地加总看一遍。"""
    _, _, _, assets, _ = market
    by_date = {r["date"]: r for r in held["rows"]}
    dates = sorted(by_date)
    series = {"指数": {d: by_date[d]["r_s"] for d in dates}, **{label: assets[name] for name, label in ASSETS}}
    out = {"index_vs_if": ols([by_date[d]["r_s"] for d in dates], [by_date[d]["r_f"] for d in dates]),
           "index_vs_near_month": ols([r["r_s"] for r in held_near["rows"]], [r["r_f"] for r in held_near["rows"]]),
           "index_vs_etf": ols([assets["etf_510300"][d] for d in dates], [by_date[d]["r_s"] for d in dates]),
           "assets": {}, "horizons": {}}
    out["index_vs_if"]["basis_chg_sd_daily"] = float(
        np.array([r["r_s"] - r["r_f"] for r in held["rows"]]).std(ddof=1))
    out["index_vs_if"]["basis_pct_mean"] = float(np.mean([r["basis_pct"] for r in held["rows"]]))
    for name, label in ASSETS:
        a = assets[name]
        full = ols([a[d] for d in dates], [by_date[d]["r_f"] for d in dates])
        years = {y: ols([a[d] for d in dates if d.startswith(y)], [by_date[d]["r_f"] for d in dates if d.startswith(y)])
                 for y in sorted({d[:4] for d in dates})}
        fit = [d for d in dates if d < "2025-01-01"]
        test = [d for d in dates if d >= "2025-01-01"]
        b_fit = ols([a[d] for d in fit], [by_date[d]["r_f"] for d in fit])
        y_test = np.array([a[d] for d in test])
        x_test = np.array([by_date[d]["r_f"] for d in test])
        out["assets"][name] = {"label": label, "full": full, "by_year": years,
                               "oos": {"fit_beta": b_fit["beta"], "fit_r2": b_fit["r2"], "n_fit": len(fit),
                                       "he_oos": float(1.0 - (y_test - b_fit["beta"] * x_test).var() / y_test.var()),
                                       "he_oos_beta_1": float(1.0 - (y_test - x_test).var() / y_test.var()),
                                       "n_test": len(test), "sd_before": float(y_test.std(ddof=1)),
                                       "sd_after": float((y_test - b_fit["beta"] * x_test).std(ddof=1))}}
    for k in (1, 5, 21):
        blocks = [dates[i:i + k] for i in range(0, len(dates) - k + 1, k)]
        f = [sum(by_date[d]["r_f"] for d in b) for b in blocks]
        out["horizons"][f"{k}d"] = {label: ols([sum(a[d] for d in b) for b in blocks], f) for label, a in series.items()}
    return out, series


# ---------- 5. 看跌期权护盘、锁汇 ----------
def put_and_fx(off):
    p = off["put_example"]
    V, beta = off["example"]["portfolio"], off["example"]["beta"]
    notional = beta * V
    prem = float(bs_put(1.0, 1.0, p["sigma"], p["r"], p["T"])[0])
    fx = off["fx_example"]
    fwd = fx["spot"] * (1 + fx["r_cny"] * fx["months"] / 12) / (1 + fx["r_usd"] * fx["months"] / 12)
    return {
        "put": {"notional": notional, "premium_pct_of_notional": prem * 100, "premium_cny": prem * notional,
                "annualized_pct_if_rolled": prem * 12 / fx["months"] * 100,
                "sigma": p["sigma"], "r": p["r"], "T": p["T"]},
        "fx": {"spot": fx["spot"], "forward": fwd, "usd": fx["usd"], "locked_cny": fwd * fx["usd"],
               "spot_wan": fx["spot"] * fx["usd"] / 1e4,
               "diff_wan": (fx["spot"] - fwd) * fx["usd"] / 1e4,
               "rate_gap_wan": fx["spot"] * (fx["r_usd"] - fx["r_cny"]) * fx["months"] / 12 * fx["usd"] / 1e4,
               "if_6.90_wan": 6.90 * fx["usd"] / 1e4, "if_7.30_wan": 7.30 * fx["usd"] / 1e4},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=100000)
    args = ap.parse_args()
    off = load_official()
    market = load_market()
    held = held_returns(market, main_contract)
    held_near = held_returns(market, near_month)
    bl = basis_life(market)
    paths = bl.pop("_paths")
    ch, asset_series = cross_hedge(market, held, held_near)
    rs = roll_spreads(held, market)
    roll_rows = rs.pop("rows")
    dh = delta_hedge(args.paths, [1, 6, 21, 63, 126, 252, 504])
    summary = {
        "index_futures": index_futures(off),
        "black_table": black_table(off),
        "delta_example": delta_example(),
        "delta_hedge": dh,
        "delta_cost": delta_cost(dh, [0.0003, 0.001, 0.003]),
        "held": {k: held[k] for k in ("first", "last", "n", "rolls", "unmatched")},
        "basis_life": bl,
        "roll_spreads": rs,
        "cross_hedge": ch,
        "put_and_fx": put_and_fx(off),
    }
    with open(os.path.join(HERE, "bench", "calc_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    # 画图要用的逐日、逐合约数据单独存
    with open(os.path.join(HERE, "bench", "series.json"), "w", encoding="utf-8") as f:
        json.dump({"held": held["rows"], "assets": asset_series, "basis_paths": paths, "rolls": roll_rows},
                  f, ensure_ascii=False)
    print("ok", args.paths, "paths;", held["n"], "days,", held["rolls"], "rolls;", bl["n_contracts"], "contracts;",
          rs["n"], "roll spreads")


if __name__ == "__main__":
    main()
