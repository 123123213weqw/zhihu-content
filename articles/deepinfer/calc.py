#!/usr/bin/env python3
"""DeepInfer 一篇里引用的每个数,都在这里算一遍。输出 bench/calc_summary.json,图和正文都从它读。

两类数:
  一是官方数字,原样抄在 bench/official.json 里,每条带出处;这里只做换算(每天多少 token 每秒、
    峰值反推、SWA 重放省了多少字节、变长验证省了多少草稿 token)。
  二是自己算的:用仓库里那份 EPLB 贪心算法(depinfer/model_executor/layers/tilelang_ops/
    eplb_schedule.py 的 eplb_replicate_ref),在一组合成的专家负载上跑一遍,看冗余专家把那
    个"最慢卡/平均"的不均衡度压到多少。合成负载不是线上数据,只用来演示算法。
运行:python3 calc.py
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
off = json.load(open(os.path.join(HERE, "bench", "official.json")))

out = {"meta": off["meta"]}

# ---- 1. 每天 155 万亿 token,摊到每秒是多少 ---------------------------------------------------------
d = off["deepinfer"]
out["throughput"] = {
    "tokens_per_day": d["tokens_per_day"],
    "tokens_per_second": d["tokens_per_day"] / 86400,
    "revenue": d["revenue_per_accel_hour_usd"],
    "source": d["source_revenue"],
}

# ---- 2. FlashMLA 在昇腾 950 上的百分比,反推硬件峰值 -------------------------------------------------
a = off["ascend"]
sep, nov = a["flashmla_sep30"], a["flashmla_nov26"]
out["ascend_peak"] = {
    "sep30_prefill_peak": sep["prefill_tflops"] / (sep["prefill_peak_pct"] / 100),
    "sep30_decode_peak": sep["decode_tflops"] / (sep["decode_peak_pct"] / 100),
    "nov26_prefill_peak": nov["prefill_tflops"] / (nov["prefill_peak_pct"] / 100),
    "nov26_decode_peak": nov["decode_tflops"] / (nov["decode_peak_pct"] / 100),
    "nov26": nov, "sep30": sep, "source": a["source"],
}

# ---- 3. SWA 重放:精确重算要跑多少 token,重放只要多少 ----------------------------------------------
s = off["swa"]
per_seq_bytes = s["layers"] * s["tokens_per_seq"] * s["bytes_per_token"]
exact_bytes = s["layers"] * s["exact_recompute_tokens"] * s["bytes_per_token"]
out["swa"] = {
    **s,
    "per_seq_bytes": per_seq_bytes,
    "exact_bytes": exact_bytes,
    "exact_over_replay": exact_bytes / per_seq_bytes,          # 按要重算的 KV 字节算的比例
    "tokens_ratio": s["exact_recompute_tokens"] / s["replay_tokens"],
    "source": s["source"],
}

# ---- 4. DSpark:变长验证省了多少草稿 token,换来多少吞吐 --------------------------------------------
rows = []
for r in off["dspark"]["rows"]:
    rows.append({
        **r,
        "verified_cut_pct": (1 - r["dyn_verified"] / r["fixed_verified"]) * 100,
        "accepted_cut_pct": (1 - r["dyn_accepted"] / r["fixed_accepted"]) * 100,
    })
out["dspark"] = {"rows": rows, "source": off["dspark"]["source"]}
prod = [r for r in rows if r["conc"] == 60][0]
out["dspark"]["production_point"] = prod

# ---- 5. EPLB:用仓库里的贪心算法,在合成负载上跑 ------------------------------------------------------
# 设定:128 个逻辑专家,16 张卡,每卡 8 个槽位;负载按 Zipf 分布,前几个专家特别热。
# 不给冗余专家时,编号相邻的专家落在同一张卡上(0-7 在 0 号卡),最热的全挤在一起。
# 给每卡 r 个冗余槽位,贪心算法决定复制哪个专家;被复制的专家,它的负载在几份副本之间均分。
NUM_EXPERTS, NUM_RANKS, SLOTS = 128, 16, 8
ZIPF_ALPHA = 0.9
TOTAL = 1e9


def zipf_tokens():
    w = [1.0 / (i + 1) ** ZIPF_ALPHA for i in range(NUM_EXPERTS)]
    z = sum(w)
    return [TOTAL * x / z for x in w]


def greedy(tokens, redundant_total):
    """eplb_replicate_ref 的同一套贪心:score = tokens/count,每次复制 '复制之后最大 score 降得最多' 的专家。"""
    count = [1] * NUM_EXPERTS
    picks = []
    for _ in range(redundant_total):
        # 每层(这里只有一层)挑一个专家,使替换后的最大 score 最小
        best, best_key = None, None
        for e in range(NUM_EXPERTS):
            score = tokens[e] / count[e]
            after = tokens[e] / (count[e] + 1)
            key = max(after, max(tokens[x] / count[x] for x in range(NUM_EXPERTS) if x != e))
            if best is None or key < best_key:
                best, best_key = e, key
        count[best] += 1
        picks.append(best)
    return count, picks


def moe_lb(count):
    """把每个专家的负载按副本数均分,再按槽位落到卡上,算 最慢卡/平均。"""
    physical = NUM_EXPERTS + sum(c - 1 for c in count)
    per_rank = physical // NUM_RANKS
    load = [0.0] * NUM_RANKS
    p = 0
    for e in range(NUM_EXPERTS):
        share = TOKENS[e] / count[e]
        for _ in range(count[e]):
            load[p // per_rank] += share
            p += 1
    mean = sum(load) / NUM_RANKS
    return max(load) / mean, physical, per_rank


TOKENS = zipf_tokens()
sweep = []
for r in range(0, 9):
    count, picks = greedy(TOKENS, NUM_RANKS * r)
    lb, physical, per_rank = moe_lb(count)
    sweep.append({"redundant_per_rank": r, "physical": physical, "per_rank": per_rank,
                  "moe_lb": lb, "picks": picks})
out["eplb_toy"] = {
    "setting": {"experts": NUM_EXPERTS, "ranks": NUM_RANKS, "slots": SLOTS,
                "zipf_alpha": ZIPF_ALPHA, "tokens": TOTAL},
    "baseline_lb": sweep[0]["moe_lb"],
    "sweep": sweep,
    "note": "合成负载,不是线上数据;只演示仓库里那份贪心算法怎么选冗余专家",
    "source_code": "deepinfer/model_executor/layers/tilelang_ops/eplb_schedule.py#L14",
}

# ---- 6. 昇腾那批发布的规模 --------------------------------------------------------------------------
out["releases"] = a["releases"]

# ---- 7. 开源边界 -------------------------------------------------------------------------------------
out["scope"] = off["open_scope"]

with open(os.path.join(HERE, "bench", "calc_summary.json"), "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)


def p(k, v):
    print("%-26s %s" % (k, json.dumps(v, ensure_ascii=False, default=str)[:360]))


p("每天 token -> 每秒", "{:,.0f}".format(out["throughput"]["tokens_per_second"]))
p("昇腾峰值反推", {k: round(v, 1) for k, v in out["ascend_peak"].items() if isinstance(v, float)})
p("SWA", {"每序列字节": per_seq_bytes, "精确重算字节": exact_bytes, "倍数": round(out["swa"]["exact_over_replay"], 1), "token 比": out["swa"]["tokens_ratio"]})
p("DSpark 生产点", {"conc": prod["conc"], "验证减少 %": round(prod["verified_cut_pct"], 1), "接受减少 %": round(prod["accepted_cut_pct"], 1), "吞吐 +%": prod["gain_pct"]})
p("EPLB 合成负载", [(r["redundant_per_rank"], round(r["moe_lb"], 3)) for r in sweep])
p("EPLB 第一个复制的是", sweep[1]["picks"][:6] if len(sweep) > 1 else None)
p("发布规模", [(r["repo"], r["files"]) for r in out["releases"]])
