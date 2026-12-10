#!/usr/bin/env python3
"""下载文章用的真实行情(新浪财经接口,经 akshare),存成 bench/data/*.csv。

在 WZU_V100 上跑:./venv/bin/python fetch_data.py
取四样:IF 主力连续、2017 年以来到期的全部季月合约(IF 的 03/06/09/12)、沪深300 指数、
一只沪深300ETF 和四只个股的日线。个股和 ETF 用前复权价,这里只用日收益。
"""
import os
import time

import akshare as ak

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bench", "data")
END = "20261209"
STOCKS = [("sh510300", "etf_510300"), ("sh600519", "stock_600519"), ("sz300750", "stock_300750"),
          ("sh601318", "stock_601318"), ("sh600036", "stock_600036")]


def save(df, name):
    df = df.copy()
    df["date"] = df["date"].astype(str)
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    print(name, df.shape, df["date"].iloc[0], df["date"].iloc[-1], flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    save(ak.futures_zh_daily_sina(symbol="IF0"), "if_main")
    for yy in range(17, 27):
        for mm in ("03", "06", "09", "12"):
            sym = f"IF{yy}{mm}"
            try:
                df = ak.futures_zh_daily_sina(symbol=sym)
                if len(df):
                    save(df, "if_" + sym)
            except Exception as e:  # 早期合约接口里没有,跳过
                print(sym, "skip", type(e).__name__, flush=True)
            time.sleep(0.5)
    idx = ak.index_zh_daily_sina(symbol="sh000300")
    save(idx[idx["date"].astype(str) >= "2016-01-01"], "index_000300")
    for sym, name in STOCKS:
        df = None
        for fn in (lambda: ak.stock_zh_a_daily(symbol=sym, start_date="20230101", end_date=END, adjust="qfq"),
                   lambda: ak.fund_etf_hist_sina(symbol=sym),
                   lambda: ak.stock_zh_a_daily(symbol=sym, start_date="20230101", end_date=END, adjust="")):
            try:
                df = fn()
                break
            except Exception as e:
                print(name, "retry", type(e).__name__, flush=True)
            time.sleep(1.0)
        if df is None:
            print(name, "FAIL", flush=True)
            continue
        df["date"] = df["date"].astype(str)
        save(df[df["date"] >= "2023-01-01"], name)


if __name__ == "__main__":
    main()
