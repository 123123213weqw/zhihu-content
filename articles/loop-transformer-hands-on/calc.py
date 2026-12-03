#!/usr/bin/env python3
"""Loop Transformer 实践一篇里引用的每个数,都在这里从 gated-loops 仓库的原始记录重算一遍。

输入是仓库 results/ 下的 jsonl 和 identity/ 下的文本日志(--repo 指到仓库根目录,数字固定在提交 53999b0),
输出 bench/calc_summary.json,图和正文都从它读。README 里的数是仓库自带的 scripts/ 算的;这里不调用
那些脚本,按同样的定义(同一道题或同一个块上逐对相减、配对 bootstrap、种子间取均值和样本标准差)独立
重算一遍,两边对得上的数才进正文。

只有一处没有原始记录:合成任务里"第几遍之后答案可读"那张表,探针的输出没有入库,这里抄的是 README,
单独标了来源。

运行: python3 calc.py --repo /path/to/gated-loops
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("GATED_LOOPS_REPO", "/tmp/gated-loops-src"))
args = ap.parse_args()
R = os.path.join(args.repo, "results")
out = {}


# ---- 小工具 ---------------------------------------------------------------------------------------------
def jl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def mean(xs):
    return float(np.mean(xs))


def boot(d, n=4000, groups=None):
    """配对 bootstrap:均值、2.5% 分位、97.5% 分位。给了 groups 就按组重采样(同一道题的 50 次改数一起动)。"""
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(0)
    chunks = []
    if groups is None:
        for _ in range(0, n, 200):
            idx = rng.integers(0, len(d), size=(200, len(d)))
            chunks.append(d[idx].mean(1))
    else:
        by = OrderedDict()
        for g, v in zip(groups, d):
            by.setdefault(g, []).append(v)
        keys = list(by)
        arrs = [np.asarray(by[k]) for k in keys]
        for _ in range(0, n, 200):
            pick = rng.integers(0, len(keys), size=(200, len(keys)))
            chunks.append(np.array([np.concatenate([arrs[k] for k in row]).mean() for row in pick]))
    m = np.concatenate(chunks)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ms(vals):
    """种子间的均值和样本标准差。"""
    v = [float(x) for x in vals]
    mu = sum(v) / len(v)
    sd = (sum((x - mu) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
    return {"mean": mu, "sd": sd, "n": len(v), "values": v}


def mcnemar(a, b):
    """a 对 b 的配对准确率:只有 a 对的题数、只有 b 对的题数、精确二项检验的双侧 p。"""
    x = sum(1 for p, q in zip(a, b) if p and not q)
    y = sum(1 for p, q in zip(a, b) if q and not p)
    if x + y == 0:
        return x, y, 1.0
    k, n = min(x, y), x + y
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return x, y, min(1.0, p)


def read_run(sub, tag):
    """一个 run:第一行是配置,之后每次评估一行。没跑完的 run 也返回,由调用方看 done。"""
    path = os.path.join(R, sub, tag + ".jsonl")
    if not os.path.exists(path):
        return None
    recs = list(jl(path))
    rows = [r for r in recs if "samples" in r or "blocks" in r]
    if not rows:
        return None
    first = recs[0]
    planned = first.get("config", {}).get("steps")
    return {"tag": tag, "sub": sub, "cfg": first.get("config", {}), "passes": first.get("passes"),
            "rows": rows, "last": rows[-1], "done": planned is None or rows[-1]["step"] >= planned}


def block_losses(row):
    b = row["blocks"]
    return np.asarray(next(iter(b.values())), dtype=float)


def per_step(run):
    return {r["step"]: block_losses(r) for r in run["rows"] if "blocks" in r}


# ---- 1. 从零训练:五个栈 ------------------------------------------------------------------------------------------------
SCRATCH = [  # 名字,标签前缀,种子
    ("dense-24", "dense24_s", [0, 1, 2]), ("dense-12", "dense12_s", [0, 1, 2]), ("loop-12x2", "loop12_s", [0, 1, 2]),
    ("mid-12", "mid12_s", [0, 1, 2]), ("adjacent-12x2", "adj12_s", [0, 1]),
    ("mid-12x3", "mid12x3_s", [0, 1]), ("dense-12 at 48k steps", "dense12_48k_s", [0]),
    ("loop-8x3", "loop8x3_s", [0, 1]), ("dense-8", "dense8_s", [0, 1]), ("loop-6x4", "loop6x4_s", [0]), ("dense-6", "dense6_s", [0]),
    ("dense-16", "dense16_s", [0]), ("dense-20", "dense20_s", [0]),
    ("mid-1-12x2", "mid1_12_s", [0]), ("mid-4-12x2", "mid4_12_s", [0]),
    ("dense-12 at 5e-4", "dense12_l5_s", [0, 1, 2]), ("loop-12x2 at 5e-4", "loop12_l5_s", [0, 1, 2]),   # README 写三个种子,种子 2 的日志还没入库
    ("dense-12 at 2e-3", "dense12_l20_s", [0, 1, 2]), ("loop-12x2 at 2e-3", "loop12_l20_s", [0, 1, 2]),
]
BENCH = ["valid", "gsm8k_test", "gsmplus", "gsmsym", "gsm1k"]
E = os.path.join(R, "math_scratch", "eval")
PROBLEMS = {b: [json.loads(l) for l in open(os.path.join(R, "math_scratch", "problems", b + ".jsonl"))]
            for b in BENCH if os.path.exists(os.path.join(R, "math_scratch", "problems", b + ".jsonl"))}

arms = OrderedDict()
for name, tag, seeds in SCRATCH:
    recs = []
    for s in seeds:
        run = read_run("math_scratch", f"{tag}{s}")
        if not run:
            continue
        t = f"{tag}{s}"
        rec = {"seed": s, "tag": t, "passes": run["passes"], "steps": run["cfg"].get("steps"), "lr": run["cfg"].get("lr"),
               "arch": run["cfg"].get("arch"), "loops": run["cfg"].get("loops"),
               "min": run["last"]["min"], "done": run["done"]}
        with open(os.path.join(R, "math_scratch", t + ".jsonl")) as f:
            head = json.loads(f.readline())
        rec["params_body"], rec["params_all"] = head["params_body"], head["params_all"]
        if run["done"]:
            rec["loss"] = mean(run["last"]["samples"])
            rec["samples"] = [float(x) for x in run["last"]["samples"]]
            rec["n_heldout"] = len(rec["samples"])
            rec["curve"] = {r["step"]: mean(r["samples"]) for r in run["rows"] if "samples" in r}
        for b in BENCH:
            sc = load_json(os.path.join(E, f"{t}.{b}.score.json"))
            if os.path.exists(os.path.join(E, f"{t}.{b}.jsonl")):
                oks = [json.loads(l)["ok"] for l in open(os.path.join(E, f"{t}.{b}.jsonl"))]
            else:
                oks = None
            if sc is None and oks is not None:   # 有逐题结果、汇总文件没入库:准确率直接从逐题结果算
                sc = {"acc": sum(oks) / len(oks), "n": len(oks)}
            if sc is None:
                continue
            rec[b] = {"acc": sc["acc"], "n": sc["n"], "capped": sc.get("capped"), "mean_tokens": sc.get("mean_tokens"), "ok": oks}
        mj = load_json(os.path.join(E, f"{t}.gsmplus.maj8.json"))
        if mj:
            rec["maj8"] = {"acc_maj": mj["acc_maj"], "acc_greedy_of_samples": mj["acc_greedy_of_samples"], "k": mj["k"], "temp": mj["temp"]}
        nl = load_json(os.path.join(E, f"{t}.gsmplus_sol.nll.json"))
        if nl and isinstance(nl, dict):
            rec["foreign_nll"] = nl.get("nll", nl.get("loss", nl.get("mean")))
        recs.append(rec)
    arms[name] = {"tag": tag, "seeds": recs}

# 每个 run 的机时:日志里最后一行的 min 字段
minutes = []
for p in glob.glob(os.path.join(R, "math_scratch", "*.jsonl")):
    if os.path.basename(p).split(".")[0] in PROBLEMS or os.path.basename(p) in ("gsm8k_test.math_scratch.jsonl",):
        continue
    try:
        recs = [r for r in jl(p) if "min" in r]
    except Exception:
        continue
    if recs:
        minutes.append((os.path.basename(p)[:-6], recs[-1]["min"]))


def arm_seed(name, s):
    for r in arms[name]["seeds"]:
        if r["seed"] == s:
            return r
    return None


def loss_contrast(a, b):
    per = []
    for s in [r["seed"] for r in arms[a]["seeds"]]:
        ra, rb = arm_seed(a, s), arm_seed(b, s)
        if ra and rb and ra["done"] and rb["done"]:
            m, lo, hi = boot([x - y for x, y in zip(ra["samples"], rb["samples"])])
            per.append((s, m, lo, hi))
    if not per:
        return None
    return {**ms([p[1] for p in per]), "per_seed": [{"seed": s, "diff": m, "lo": lo, "hi": hi} for s, m, lo, hi in per]}


def acc_contrast(a, b, bench):
    per = []
    groups = [p["template"] for p in PROBLEMS[bench]] if bench == "gsmsym" else None
    for s in [r["seed"] for r in arms[a]["seeds"]]:
        ra, rb = arm_seed(a, s), arm_seed(b, s)
        if ra and rb and bench in ra and bench in rb:
            m, lo, hi = boot([x - y for x, y in zip(ra[bench]["ok"], rb[bench]["ok"])], groups=groups)
            x, y, p = mcnemar(ra[bench]["ok"], rb[bench]["ok"])
            per.append({"seed": s, "diff": m, "lo": lo, "hi": hi, "only_first": x, "only_second": y, "p": p})
    if not per:
        return None
    return {**ms([q["diff"] for q in per]), "per_seed": per}


def arm_mean(name, key, sub=None):
    v = [r[key] if sub is None else r[key][sub] for r in arms[name]["seeds"] if key in r]
    return ms(v) if v else None


scratch = {"arms": {}, "contrasts": {}, "gpu_hours": sum(m for _, m in minutes) / 60, "runs_timed": len(minutes),
           "one_run_hours": {n: (arms[n]["seeds"][0]["min"] / 60 if arms[n]["seeds"] else None) for n in ("loop-12x2", "dense-12", "dense-24")}}
for name in arms:
    a = arms[name]
    scratch["arms"][name] = {
        "tag": a["tag"], "params_body": a["seeds"][0]["params_body"] if a["seeds"] else None,
        "params_all": a["seeds"][0]["params_all"] if a["seeds"] else None, "passes": a["seeds"][0]["passes"] if a["seeds"] else None,
        "n_seeds": len(a["seeds"]), "n_done": sum(r["done"] for r in a["seeds"]),
        "loss": arm_mean(name, "loss"), "loss_values": [r.get("loss") for r in a["seeds"]],
        **{b: arm_mean(name, b, "acc") for b in BENCH},
        "foreign_nll": arm_mean(name, "foreign_nll"),
        "maj8_acc_maj": arm_mean(name, "maj8", "acc_maj"),
    }
scratch["curves_seed0"] = {n: (arms[n]["seeds"][0].get("curve") if arms[n]["seeds"] else None) for n in arms}
for a, b in [("loop-12x2", "dense-12"), ("loop-12x2", "dense-24"), ("dense-12", "dense-24"), ("mid-12", "dense-12"),
             ("mid-12", "dense-24"), ("mid-12", "loop-12x2"), ("adjacent-12x2", "loop-12x2"),
             ("mid-12x3", "mid-12"), ("mid-12x3", "dense-24"), ("dense-12 at 48k steps", "loop-12x2"),
             ("dense-12 at 48k steps", "dense-24"), ("loop-8x3", "dense-8"), ("loop-8x3", "dense-12"),
             ("loop-6x4", "dense-6"), ("loop-6x4", "dense-12"), ("mid-1-12x2", "mid-12"), ("mid-4-12x2", "mid-12"),
             ("loop-12x2 at 5e-4", "dense-12 at 5e-4"), ("loop-12x2 at 2e-3", "dense-12 at 2e-3"),
             ("mid-12x3", "dense-12 at 48k steps"), ("adjacent-12x2", "dense-12"), ("mid-4-12x2", "dense-12"), ("mid-1-12x2", "dense-12")]:
    c = {"loss": loss_contrast(a, b)}
    for bench in ("valid", "gsm8k_test", "gsmplus", "gsmsym", "gsm1k"):
        c[bench] = acc_contrast(a, b, bench)
    scratch["contrasts"][f"{a} - {b}"] = c
L = {n: scratch["arms"][n]["loss"]["mean"] for n in ("dense-24", "dense-12", "loop-12x2", "mid-12", "adjacent-12x2") if scratch["arms"][n]["loss"]}
A = {n: scratch["arms"][n]["valid"]["mean"] for n in L if scratch["arms"][n]["valid"]}
scratch["recovered"] = {
    "loop-12x2": {"loss": (L["dense-12"] - L["loop-12x2"]) / (L["dense-12"] - L["dense-24"]),
                  "acc": (A["loop-12x2"] - A["dense-12"]) / (A["dense-24"] - A["dense-12"])},
    "mid-12": {"loss": (L["dense-12"] - L["mid-12"]) / (L["dense-12"] - L["dense-24"]),
               "acc": (A["mid-12"] - A["dense-12"]) / (A["dense-24"] - A["dense-12"])},
    "adjacent-12x2": {"loss": (L["dense-12"] - L["adjacent-12x2"]) / (L["dense-12"] - L["dense-24"])},
}
# 每个 loop 相当于多大的稠密模型:在种子 0 的稠密曲线上(6/8/12/16/20/24 层都跑完了)按损失线性插值
_dense_curve = sorted((scratch["arms"][n]["params_body"] / 1e6, scratch["arms"][n]["loss_values"][0]) for n in ("dense-6", "dense-8", "dense-12", "dense-16", "dense-20", "dense-24"))
_dx = [x for x, _ in _dense_curve]
_dy = [y for _, y in _dense_curve]
scratch["equivalent_dense_m"] = {}
for n in ("loop-12x2", "mid-12", "adjacent-12x2", "loop-8x3", "loop-6x4", "mid-12x3"):
    y = scratch["arms"][n]["loss_values"][0]
    scratch["equivalent_dense_m"][n] = {"loss_seed0": y, "params_m": scratch["arms"][n]["params_body"] / 1e6,
                                        "dense_m": (float(np.interp(-y, [-v for v in _dy], _dx)) if y < _dy[0] else None),
                                        "below_dense24": bool(y < _dy[-1])}
# loop 对 dense-12 的领先是哪一步出现的:三种子均值按步
steps = sorted(set.intersection(*(set(arm_seed("loop-12x2", s)["curve"]) for s in (0, 1, 2))) &
                   set.intersection(*(set(arm_seed("dense-12", s)["curve"]) for s in (0, 1, 2))) &
                   set.intersection(*(set(arm_seed("dense-24", s)["curve"]) for s in (0, 1, 2))))
scratch["by_step"] = {st: {"loop_minus_dense12": mean([arm_seed("loop-12x2", s)["curve"][st] - arm_seed("dense-12", s)["curve"][st] for s in (0, 1, 2)]),
                           "loop_minus_dense24": mean([arm_seed("loop-12x2", s)["curve"][st] - arm_seed("dense-24", s)["curve"][st] for s in (0, 1, 2)])}
                      for st in steps}
out["scratch"] = scratch

# ---- 2. 合成任务:指针追踪 ------------------------------------------------------------------------------------------------
def ptr_final(tags, depth):
    accs = []
    for t in tags:
        p = os.path.join(R, "loopgate", t + ".jsonl")
        if not os.path.exists(p):
            continue
        rows = [r for r in jl(p) if "acc" in r]
        if rows and depth in rows[-1]["acc"]:
            accs.append(rows[-1]["acc"][depth])
    return {f"ptr{h}": ms([a[f"ptr{h}"] for a in accs]) for h in range(1, 9)} | {"n": len(accs), "steps": rows[-1]["step"] if accs else None}


out["synthetic"] = {
    "loop 4 layers x6": ptr_final(["t24_fixed", "v_fixed_s1", "v_fixed_s2"], "6"),
    "plain 24 layers": ptr_final(["v_plain24_s0", "v_plain24_s1", "v_plain24_s2"], "1"),
    "plain 16 layers": ptr_final(["v_plain16_s0", "v_plain16_s1", "v_plain16_s2"], "1"),
    # 探针输出没有入库,这张表抄自 README 第 2 节(probe_loop.py 的输出)
    "readable_after_pass": {"source": "README.md section 2 (probe_loop.py, output not committed)",
                            "rows": {"start": [1.00, 1.00, 1.00, 1.00, 1.00], "after 1 hop": [0.17, 1.00, 1.00, 1.00, 1.00],
                                     "after 2 hops": [0.17, 0.17, 1.00, 1.00, 1.00], "after 3 hops": [0.17, 0.20, 0.20, 0.99, 1.00],
                                     "after 4 hops": [0.17, 0.19, 0.25, 0.25, 1.00]}},
}

# ---- 3. 给现成模型加一遍:同算力下输 ------------------------------------------------------------------------------------
r8 = {}
for arm in ("dense", "loop2", "loop4", "unsh2"):
    for s in (0, 1, 2):
        r8[(arm, s)] = read_run("retrofit8", f"r8_{arm}_s{s}")
r8_steps = {arm: r8[(arm, 0)]["last"]["step"] for arm in ("dense", "loop2", "loop4", "unsh2") if r8[(arm, 0)]}


def retrofit_contrast(a, b, step=None):
    per = []
    for s in (0, 1, 2):
        ra, rb = r8.get((a, s)), r8.get((b, s))
        if not ra or not rb:
            continue
        if step is None:
            xa, xb = block_losses(ra["last"]), block_losses(rb["last"])
        else:
            xa, xb = per_step(ra)[step], per_step(rb)[step]
        d = xa - xb
        m, lo, hi = boot(d)
        per.append((s, m, lo, hi))
    return {**ms([p[1] for p in per]), "per_seed": [{"seed": s, "diff": m, "lo": lo, "hi": hi} for s, m, lo, hi in per]} if per else None


out["retrofit8"] = {
    "steps": r8_steps,
    "equal_flops": {f"{a} - {b}": retrofit_contrast(a, b) for a, b in (("dense", "loop2"), ("dense", "loop4"), ("dense", "unsh2"), ("unsh2", "loop2"))},
    "equal_tokens_step2000": {f"{a} - {b}": retrofit_contrast(a, b, 2000) for a, b in (("dense", "loop2"), ("dense", "loop4"), ("dense", "unsh2"), ("unsh2", "loop2"))},
    "final_loss": {arm: {str(s): (mean(block_losses(r8[(arm, s)]["last"])) if r8.get((arm, s)) else None) for s in (0, 1, 2)} for arm in r8_steps},
}

# ---- 4. 第四种预算:调度 ---------------------------------------------------------------------------------------------------
WINDOWS = ["2_6", "5_9", "9_13", "17_21"]
sched = {"by_step": {}, "windows": {}}
for w in WINDOWS:
    rows_long, rows_sched, cnt = {}, {}, {"behind": 0, "total": 0, "ahead": None}
    per2000_long, per2000_sched, perlast_sched, perflops = [], [], [], []
    sched_vs_long_2000, sched_vs_long_last = [], []
    for s in (0, 1, 2):
        loop = read_run("retrofit10", f"c_{w}_s{s}")
        dl = read_run("retrofit10", f"c_dense_s{s}")
        ds = read_run("retrofit11", f"cd12_s{s}")
        if not (loop and dl and ds):
            continue
        pl, p_long, p_sched = per_step(loop), per_step(dl), per_step(ds)
        last = loop["last"]["step"]
        for st in pl:
            if st not in p_long:
                continue
            rows_long.setdefault(st, []).append(float(np.mean(pl[st] - p_long[st])))
        for st in pl:
            if st not in p_sched:
                continue
            d = float(np.mean(pl[st] - p_sched[st]))
            rows_sched.setdefault(st, []).append(d)
            if st >= 1500:   # 第 1500 步到终点,每次评估算一次:README 的"96 次里落后 95 次"
                cnt["total"] += 1
                cnt["behind"] += d > 0
                if not cnt.get("ahead") or d < cnt["ahead"][0]:
                    cnt["ahead"] = [d, s, st] if d <= 0 else cnt["ahead"]
        for tgt, ps in ((per2000_long, p_long), (per2000_sched, p_sched)):
            m, lo, hi = boot(pl[2000] - ps[2000])
            tgt.append((m, lo, hi))
        m, lo, hi = boot(pl[last] - p_sched[last])
        perlast_sched.append((m, lo, hi))
        m, lo, hi = boot(pl[last] - p_long[dl["last"]["step"]])
        perflops.append((m, lo, hi))
        m, lo, hi = boot(p_sched[2000] - p_long[2000])
        sched_vs_long_2000.append((m, lo, hi))
        m, lo, hi = boot(p_sched[last] - p_long[dl["last"]["step"]])
        sched_vs_long_last.append((m, lo, hi))
    sched["windows"][w] = {
        "loop_minus_dense_long_step2000": ms([x[0] for x in per2000_long]),
        "loop_minus_dense_long_step2000_ci": per2000_long,
        "loop_minus_dense_sched_step2000": ms([x[0] for x in per2000_sched]),
        "loop_minus_dense_sched_step2000_ci": per2000_sched,
        "loop_minus_dense_sched_last": ms([x[0] for x in perlast_sched]),
        "loop_minus_dense_sched_last_ci": perlast_sched,
        "loop_minus_dense_long_equal_flops": ms([x[0] for x in perflops]),
        "loop_minus_dense_long_equal_flops_ci": perflops,
        "count_from_1500": cnt,
    }
    sched["dense_sched_minus_long"] = {"step2000": ms([x[0] for x in sched_vs_long_2000]), "last": ms([x[0] for x in sched_vs_long_last])}
    sched["windows"][w]["by_step_long"] = {st: mean(v) for st, v in sorted(rows_long.items())}
    sched["windows"][w]["by_step_sched"] = {st: mean(v) for st, v in sorted(rows_sched.items())}
    # 终点损失按种子
    sched["windows"][w]["final_loss"] = {"loop": [mean(block_losses(read_run("retrofit10", f"c_{w}_s{s}")["last"])) for s in (0, 1, 2)],
                                     "dense_sched": [mean(block_losses(read_run("retrofit11", f"cd12_s{s}")["last"])) for s in (0, 1, 2)],
                                     "dense_long": [mean(block_losses(read_run("retrofit10", f"c_dense_s{s}")["last"])) for s in (0, 1, 2)]}
out["schedule"] = sched

# ---- 5. 层不是可互换的 ---------------------------------------------------------------------------------------------------
TWIN_FILES = {"SmolLM2-1.7B": ["full_smol17.log", "twin_smol17.log"], "Qwen3-1.7B": ["full_qwen3_17.log", "twin_qwen3.log"],
               "SmolLM-135M": ["full_smol135.log"]}
LINE = re.compile(r"^\s+(.+?)\s+([+-]\d+\.\d+)\s+\[\s*([+-]\d+\.\d+),\s*([+-]\d+\.\d+)\]")
ident = {}
for model, files in (("SmolLM2-1.7B", ["full_smol17.log", "dup_all_smol17.log", "dup_all_smol17_512blocks.log"]),
                     ("Qwen3-1.7B", ["full_qwen3_17.log", "full_qwen3_17.log", "full_qwen3_17.log"]),
                     ("SmolLM-135M", ["full_smol135.log", "full_smol135.log", "full_smol135.log"])):

    def grab(fname, label_regex):
        path = os.path.join(R, "identity", fname)
        if not os.path.exists(path):
            return {}
        res = {}
        with open(path) as f:
            for line in f:
                m = LINE.match(line)
                if m and re.match(label_regex, m.group(1)):
                    res[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
        return res

    # 消融、换权重、重排在第 1 个文件里;"把一层跑两遍"在 SmolLM2 上另有两个文件(128 块和 512 块各一份),另两个模型都在第 1 个文件里
    d = {"ablate": grab(files[0], r"ablate \d+"), "reorder": grab(files[0], r"swap|shuffle|reverse|move"),
         "drop": grab(files[0], r"drop"), "dup": grab(files[1], r"dup|append"), "dup512": grab(files[2], r"dup|append")}
    # 换权重的实验:SmolLM2 和 Qwen3 的 twin-back 是后来单独补跑的,在 twin_ 开头的文件里
    twin = {}
    for fname in TWIN_FILES[model]:
        for lab, v in grab(fname, r"twin-").items():
            twin.setdefault(lab, v)
    d["twin"] = twin
    vals = {k: {lab: t[0] for lab, t in v.items()} for k, v in d.items()}

    def med(prefix):
        xs = [x for lab, x in vals["twin"].items() if lab.startswith(prefix)]
        return float(np.median(xs)) if xs else None

    single = [x for lab, x in vals["dup"].items() if re.match(r"dup \d+$", lab)]
    mid = [x for lab, x in vals["ablate"].items() if lab.split()[-1].isdigit() and int(lab.split()[-1]) >= 3]
    worst = sorted(vals["ablate"].items(), key=lambda kv: -kv[1])[:4]
    rest = sorted(vals["ablate"].values(), reverse=True)[len(worst):]   # 去掉最贵的四层(三个模型各取最贵的几层,和 README 一致)
    ident[model] = {
        "baseline_loss": None,
        "ablate": vals["ablate"],
        "ablate_worst": worst,
        "ablate_median": float(np.median(list(vals["ablate"].values()))) if vals["ablate"] else None,
        "ablate_better_gone": sorted(lab for lab, x in vals["ablate"].items() if x < 0),
        "ablate_rest": {"median": float(np.median(rest)), "max": rest[0]} if rest else None,
        "twin_next_median": med("twin-next"), "twin_far_median": med("twin-far"), "twin_back_median": med("twin-back"),
        "twin": vals["twin"], "reorder": vals["reorder"], "drop": vals["drop"], "dup": vals["dup"],
        "dup512": {lab: t[0] for lab, t in d["dup512"].items()},
        "dup_single_median": float(np.median(single)) if single else None,
    }
    if ident[model]["twin_far_median"] and ident[model]["twin_next_median"]:
        ident[model]["far_over_next"] = ident[model]["twin_far_median"] / ident[model]["twin_next_median"]
out["identity"] = ident

# ---- 6. 继续预训练:门开到多大,优势跟不跟着优化器走 ------------------------------------------------------------------------
PRE = [  # 优化器,学习率,种子,loop 的 run,对照组的 run
    ("adamw", 1e-5, 0, "pretrain1/p_17_21_s0", "pretrain1/p_ctrl_s0"),
    ("adamw", 1e-5, 0, "rep_l40/l_17_21_s0", "rep_l40/l_ctrl_s0"),
    ("adamw", 1e-5, 1, "rep_l40/l_17_21_s1", "rep_l40/l_ctrl_s1"),
    ("adamw", 1e-5, 2, "rep_l40/l_17_21_s2", "rep_l40/l_ctrl_s2"),
    ("adamw", 2.5e-6, 1, "lr_l40/k_17_21_a25", "lr_l40/k_ctrl_a25"),
    ("adamw", 5e-6, 1, "lr_l40/k_17_21_a5", "lr_l40/k_ctrl_a5"),
    ("adamw", 2e-5, 1, "lr_l40/k_17_21_a20", "lr_l40/k_ctrl_a20"),
    ("adafactor", 1e-5, 0, "rep4090/r4_17_21_s0", "rep4090/r4_ctrl_s0"),
    ("adafactor", 1e-5, 1, "rep4090/r4_17_21_s1", "rep4090/r4_ctrl_s1"),
    ("adafactor", 5e-6, 0, "rep4090/r4_17_21_d5", "rep4090/r4_ctrl_d5"),
    ("adafactor", 2e-5, 0, "rep4090/r4_17_21_d20", "rep4090/r4_ctrl_d20"),
]


def gate_size(run):
    zg = run["last"].get("zero_gates")
    if zg:
        return mean([g["mean_abs"] for g in zg])
    return None


def pair(loop_path, ctrl_path, equal_step=12000):
    sub, lt = loop_path.split("/")
    csub, ct = ctrl_path.split("/")
    loop, ctrl = read_run(sub, lt), read_run(csub, ct)
    if not loop or not ctrl:
        return None
    pl, pc = per_step(loop), per_step(ctrl)
    res = {"loop_final": mean(pl[loop["last"]["step"]]), "ctrl_final": mean(pc[ctrl["last"]["step"]]),
           "loop_steps": loop["last"]["step"], "ctrl_steps": ctrl["last"]["step"], "gate": gate_size(loop),
           "lr": loop["cfg"].get("lr"), "optim": loop["cfg"].get("optim"), "compile": loop["cfg"].get("compile"),
           "ctrl_cfg": {k: ctrl["cfg"].get(k) for k in ("lr", "optim", "steps", "compile")}}
    if loop["cfg"].get("variant") != "mid_fixed" and 0 in pl and 0 in pc:
        res["step0"] = (mean(pl[0]), mean(pc[0]))
    res["equal_flops"] = boot(pl[loop["last"]["step"]] - pc[ctrl["last"]["step"]])
    if equal_step in pl and equal_step in pc:
        res["equal_steps"] = boot(pl[equal_step] - pc[equal_step])
    res["by_step"] = {st: float(np.mean(pl[st] - pc[st])) for st in pl if st in pc}
    return res


pre = []
for optim, lr, s, lp, cp in PRE:
    r = pair(lp, cp)
    if r:
        pre.append({"optim": optim, "lr": lr, "seed": s, "loop": lp, "ctrl": cp, **r})
pre_by = {}
for key in sorted({(p["optim"], p["lr"]) for p in pre}):
    grp = [p for p in pre if (p["optim"], p["lr"]) == key]
    pre_by[f"{key[0]}@{key[1]:g}"] = {
        "seeds": [p["seed"] for p in grp],
        "ctrl_final": ms([p["ctrl_final"] for p in grp]), "loop_final": ms([p["loop_final"] for p in grp]),
        "equal_flops": ms([p["equal_flops"][0] for p in grp]), "equal_flops_ci": [p["equal_flops"] for p in grp],
        "equal_steps": ms([p["equal_steps"][0] for p in grp]) if all("equal_steps" in p for p in grp) else None,
        "gate": [p["gate"] for p in grp],
    }
extra = {
    "front window 2:6 seed 0": pair("pretrain1/p_2_6_s0", "pretrain1/p_ctrl_s0"),
    "input-dependent gate 17:21": pair("gatein1/gi_17_21_s0", "pretrain1/p_17_21_s0"),
    "input-dependent gate 2:6": pair("gatein1/gi_2_6_s0", "pretrain1/p_2_6_s0"),
    "full-strength loop 2:6 seed 0": pair("rep4090/p5_2_6_s0", "rep4090/r4_ctrl_s0"),
    "full-strength loop 2:6 seed 1": pair("rep4090/p5_2_6_s1", "rep4090/r4_ctrl_s1"),
    "dense on the loop's schedule seed 1": pair("rep_l40/l_17_21_s1", "mech_l40/c12_ctrl_s1"),
    "dense on the loop's schedule seed 2": pair("rep_l40/l_17_21_s2", "mech_l40/c12_ctrl_s2"),
    "loop versus long-schedule dense seed 1": pair("rep_l40/l_17_21_s1", "rep_l40/l_ctrl_s1"),
    "frozen-gate loop versus same-schedule dense seed 1": pair("mech_l40/fz_17_21_s1", "mech_l40/c12_ctrl_s1"),
    "frozen-gate loop versus same-schedule dense seed 2": pair("mech_l40/fz_17_21_s2", "mech_l40/c12_ctrl_s2"),
}
# 输入门的尺寸记在别的字段里
for nm, path in (("input-dependent gate 17:21", "gatein1/gi_17_21_s0"), ("input-dependent gate 2:6", "gatein1/gi_2_6_s0")):
    run = read_run(*path.split("/"))
    if run:
        last = run["last"]
        g = last.get("gate")
        extra[nm + " gate"] = {"gate_field": g, "keys": [k for k in last.keys() if "gate" in k]}
        for k in last.keys():
            if "gate" in k and k != "gate" and not k.startswith("zero"):
                extra[nm + " gate"][k] = last[k] if not isinstance(last[k], list) else last[k][:4]
probe = open(os.path.join(R, "rep4090", "probe_pass.txt")).read()
probe_l40 = open(os.path.join(R, "rep_l40", "probe_pass.txt")).read() if os.path.exists(os.path.join(R, "rep_l40", "probe_pass.txt")) else ""
out["pretrain"] = {"pairs": pre, "by_optimizer_rate": pre_by, "extra": extra,
                   "probe_pass_4090": probe, "probe_pass_l40": probe_l40}

# ---- 7. GSM8K:思维链上多一遍,准确率不动 -------------------------------------------------------------------------------
g = os.path.join(R, "gsm8k3", "eval")
base = load_json(os.path.join(g, "base_score.json"))
math_arms = {}
for p in sorted(glob.glob(os.path.join(g, "m_*_score.json"))):
    sc = load_json(p)
    if sc:
        math_arms[os.path.basename(p)[2:-11]] = {"acc": sc["acc"], "capped": sc.get("capped"), "mean_tokens": sc.get("mean_tokens"), "n": sc.get("n"), "ok": sc.get("ok")}
pooled = {}
for win in ("2_6", "5_9", "9_13", "17_21"):
    for st in ("s350", "s400"):
        d, xs, ys = [], 0, 0
        for s in (0, 1):
            a, b = math_arms.get(f"{win}_s{s}_{st}"), math_arms.get(f"dense_s{s}_s400")
            if a and b and a.get("ok") and b.get("ok"):
                oa, ob = a["ok"]["8192"], b["ok"]["8192"]
                d += [x - y for x, y in zip(oa, ob)]
                xs += sum(1 for x, y in zip(oa, ob) if x and not y)
                ys += sum(1 for x, y in zip(oa, ob) if y and not x)
        if d:
            m, lo, hi = boot(d)
            pooled[f"{win}_{st}"] = {"diff": m, "lo": lo, "hi": hi, "n": len(d), "only_loop": xs, "only_dense": ys}
dense_vs_base = None
db = []
for s in (0, 1):
    a, b = math_arms.get(f"dense_s{s}_s400"), base
    if a and a.get("ok") and base.get("ok"):
        db += [x - y for x, y in zip(a["ok"]["8192"], base["ok"]["8192"])]
if db:
    dense_vs_base = {"diff": boot(db)[0], "lo": boot(db)[1], "hi": boot(db)[2], "n": len(db)}
out["gsm8k"] = {"base": {k: base[k] for k in ("acc", "capped", "mean_tokens")} if base else None,
                "arms": {k: {kk: v[kk] for kk in ("acc", "capped", "mean_tokens")} for k, v in math_arms.items()},
                "pooled_vs_dense": pooled, "dense_vs_base": dense_vs_base}

# ---- 8. 继续预训练的代价:代码和常识 -------------------------------------------------------------------------------------
dmg = {}
for d in sorted(glob.glob(os.path.join(R, "pretrain_damage", "*"))):
    nm = os.path.basename(d)
    p = os.path.join(d, "score.txt")
    if not os.path.exists(p):
        continue
    try:
        with open(p) as f:
            sc = json.loads(f.readline())
        dmg[nm] = {"n": sc.get("n"), "acc": sc.get("acc"), "capped": sc.get("capped")}
    except Exception:
        pass
out["damage"] = dmg

# ---- 9. README 里的表 ------------------------------------------------------------------------------------------------------
readme = open(os.path.join(HERE, "bench", "README.md")).read()


def table_rows(title):
    sec = readme.split(title, 1)[1].split("\n## ", 1)[0]
    rows = [l for l in sec.splitlines() if l.startswith("|")]
    return [r for r in rows if not re.match(r"^\|\s*-", r)][1:]  # 去掉表头和分隔线


retr = table_rows("## Retractions")
pits = table_rows("## Pitfalls found the hard way")
out["readme_tables"] = {"retractions": retr, "n_retractions": len(retr), "pitfalls": pits, "n_pitfalls": len(pits)}

# ---- 10. 时间线 ------------------------------------------------------------------------------------------------------------
commits = []
for line in open(os.path.join(HERE, "bench", "commits.txt")):
    line = line.strip()
    if line:
        when, h, s = line.split("|", 2)
        commits.append({"when": when, "hash": h, "subject": s})
from datetime import datetime  # noqa: E402

t = [datetime.strptime(c["when"], "%Y-%m-%d %H:%M") for c in commits]
per_day = OrderedDict()
for c in commits:
    per_day.setdefault(c["when"][:10], []).append(c)
out["timeline"] = {"n_commits": len(commits), "first": commits[0]["when"], "last": commits[-1]["when"],
                   "hours": (t[-1] - t[0]).total_seconds() / 3600, "per_day": {d: len(v) for d, v in per_day.items()},
                   "commits": commits}

# ---- 11. 全仓库入库的训练机时(每个 run 日志最后一行的 min) -------------------------------------------------------------
gpu = {}
for sub in sorted(os.listdir(R)):
    tot, n = 0.0, 0
    for p in glob.glob(os.path.join(R, sub, "*.jsonl")):
        try:
            recs = [r for r in jl(p) if "min" in r and r.get("loss") is not None]
        except Exception:
            continue
        if recs:
            tot += recs[-1]["min"]
            n += 1
    if n:
        gpu[sub] = {"hours": tot / 60, "runs": n}
out["gpu_time"] = {"by_dir": gpu, "total_hours": sum(v["hours"] for v in gpu.values()), "runs": sum(v["runs"] for v in gpu.values())}

# ---- 写出 ----------------------------------------------------------------------------------------------------------------
with open(os.path.join(HERE, "bench", "calc_summary.json"), "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)


def show(k, v):
    print("%-34s %s" % (k, json.dumps(v, ensure_ascii=False, default=lambda x: round(float(x), 5))[:420]))


show("从零训练 各臂损失", {n: (round(a["loss"]["mean"], 4) if a["loss"] else None) for n, a in scratch["arms"].items()})
show("从零训练 各臂 held-out acc", {n: (round(a["valid"]["mean"], 3) if a["valid"] else None) for n, a in scratch["arms"].items()})
show("从零训练 GSM-Plus", {n: (round(a["gsmplus"]["mean"], 3) if a["gsmplus"] else None) for n, a in scratch["arms"].items()})
show("从零训练 GSM8K", {n: (round(a["gsm8k_test"]["mean"], 3) if a["gsm8k_test"] else None) for n, a in scratch["arms"].items()})
show("从零训练 GSM-Symbolic", {n: (round(a["gsmsym"]["mean"], 3) if a["gsmsym"] else None) for n, a in scratch["arms"].items()})
for k, c in scratch["contrasts"].items():
    show("  " + k + " 损失", {kk: round(c["loss"][kk], 4) for kk in ("mean", "sd")} if c["loss"] else None)
    for b in ("valid", "gsmplus", "gsmsym"):
        if c[b]:
            show("      " + b, {kk: round(c[b][kk], 4) for kk in ("mean", "sd")} | {"per_seed": [(q["seed"], round(q["diff"], 4), q["only_first"], q["only_second"], round(q["p"], 3)) for q in c[b]["per_seed"]]})
show("补回比例", scratch["recovered"])
for k in ("mid-12x3 - dense-24", "mid-12x3 - mid-12", "mid-12x3 - dense-12 at 48k steps", "mid-1-12x2 - mid-12", "mid-4-12x2 - mid-12", "loop-12x2 at 5e-4 - dense-12 at 5e-4"):
    c = scratch["contrasts"][k]
    show("  新 " + k, {"loss": (round(c["loss"]["mean"], 4), round(c["loss"]["sd"], 4), c["loss"]["n"]) if c["loss"] else None,
                     "gsmplus": [(q["seed"], round(q["diff"], 4), q["only_first"], q["only_second"], round(q["p"], 3)) for q in c["gsmplus"]["per_seed"]] if c["gsmplus"] else None,
                     "gsmsym": [(q["seed"], round(q["diff"], 4), q["only_first"], q["only_second"], round(q["p"], 3)) for q in c["gsmsym"]["per_seed"]] if c["gsmsym"] else None})
show("各臂 GSM-Plus/GSM-Symbolic 种子 0", {n: (arms[n]["seeds"][0].get("gsmplus", {}).get("acc"), arms[n]["seeds"][0].get("gsmsym", {}).get("acc")) for n in ("dense-24", "mid-12", "loop-12x2", "adjacent-12x2", "mid-12x3", "mid-1-12x2", "mid-4-12x2", "dense-12 at 48k steps", "dense-12")})
show("相当于多大的稠密模型", {k: (round(v["loss_seed0"], 4), round(v["dense_m"], 1) if v["dense_m"] else None, v["below_dense24"]) for k, v in scratch["equivalent_dense_m"].items()})
show("机时", {"gpu_hours": round(scratch["gpu_hours"], 1), "runs": scratch["runs_timed"], "one_run": scratch["one_run_hours"]})
show("合成任务", out["synthetic"])
show("retrofit8 steps", out["retrofit8"]["steps"])
for k, v in out["retrofit8"]["equal_flops"].items():
    show("  同算力 " + k, (round(v["mean"], 4), round(v["sd"], 4)) if v else None)
for k, v in out["retrofit8"]["equal_tokens_step2000"].items():
    show("  同 token " + k, (round(v["mean"], 4), round(v["sd"], 4)) if v else None)
for w, v in sched["windows"].items():
    show("调度 " + w, {"step2000 vs 3600": round(v["loop_minus_dense_long_step2000"]["mean"], 4),
                      "step2000 同调度": round(v["loop_minus_dense_sched_step2000"]["mean"], 4),
                      "last 同调度": round(v["loop_minus_dense_sched_last"]["mean"], 4),
                      "equal flops": round(v["loop_minus_dense_long_equal_flops"]["mean"], 4),
                      "count": v["count_from_1500"]})
show("  稠密 换调度后", {k: round(v["mean"], 4) for k, v in sched["dense_sched_minus_long"].items()})
for m, v in ident.items():
    show("层 " + m, {"ablate_median": v["ablate_median"], "worst": [(k, round(x, 2)) for k, x in v["ablate_worst"]],
                   "better_gone": v["ablate_better_gone"], "twin_next": v["twin_next_median"], "twin_far": v["twin_far_median"],
                   "twin_back": v["twin_back_median"], "ratio": round(v["far_over_next"], 2) if v.get("far_over_next") else None,
                   "rest": v["ablate_rest"],
                   "dup_median": v["dup_single_median"]})
    show("      dup", {k: round(x, 3) for k, x in v["dup"].items() if ":" in k or k in ("dup 0", "dup 1", "dup 22", "dup 23")})
    show("      reorder", {k: round(x, 3) for k, x in v["reorder"].items()})
for k, v in pre_by.items():
    show("预训练 " + k, {"ctrl": round(v["ctrl_final"]["mean"], 4), "loop": round(v["loop_final"]["mean"], 4),
                       "equal_flops": (round(v["equal_flops"]["mean"], 4), round(v["equal_flops"]["sd"], 4)),
                       "equal_steps": (round(v["equal_steps"]["mean"], 4), round(v["equal_steps"]["sd"], 4)) if v["equal_steps"] else None,
                       "gate": [round(x, 4) if x else None for x in v["gate"]]})
for k, v in extra.items():
    if v and isinstance(v, dict) and "loop_final" in v:
        show("  " + k, {"loop": round(v["loop_final"], 4), "ctrl": round(v["ctrl_final"], 4),
                      "equal_flops": [round(x, 4) for x in v["equal_flops"]], "step0": v.get("step0"), "gate": v.get("gate")})
    else:
        show("  " + k, v)
show("probe_pass 4090", probe[:600])
show("probe_pass l40", probe_l40[:900])
show("GSM8K base", out["gsm8k"]["base"])
show("GSM8K arms 8192", {k: round(v["acc"]["8192"], 3) for k, v in math_arms.items()})
show("GSM8K pooled", {k: (round(v["diff"], 3), round(v["lo"], 3), round(v["hi"], 3), v["only_loop"], v["only_dense"]) for k, v in pooled.items()})
show("GSM8K dense vs base", dense_vs_base)
show("代价", dmg)
show("README 表", {"撤回": len(retr), "坑": len(pits)})
show("时间线", {k: v for k, v in out["timeline"].items() if k != "commits"})
show("机时 按目录", {k: (round(v["hours"], 1), v["runs"]) for k, v in gpu.items()})
show("  合计", (round(out["gpu_time"]["total_hours"], 1), out["gpu_time"]["runs"]))
show("合成任务 其余", {k: {h: round(v["mean"], 3) for h, v in out["synthetic"][k].items() if h.startswith("ptr")} for k in ("plain 24 layers", "plain 16 layers")})
show("GSM8K 按种子", {"mid-12x3": [r.get("gsm8k_test", {}).get("acc") for r in arms["mid-12x3"]["seeds"]],
                   "dense-24": [r.get("gsm8k_test", {}).get("acc") for r in arms["dense-24"]["seeds"]],
                   "48k": [r.get("gsm8k_test", {}).get("acc"), r.get("valid", {}).get("acc")] if arms["dense-12 at 48k steps"]["seeds"] else None})
show("adj12 按种子", [(r["seed"], r.get("loss")) for r in arms["adjacent-12x2"]["seeds"]])
show("maj8", {n: [r.get("maj8", {}).get("acc_maj") for r in arms[n]["seeds"]] for n in ("dense-24", "mid-12", "dense-12")})
show("按步 loop-dense12", {k: round(v["loop_minus_dense12"], 4) for k, v in scratch["by_step"].items() if k in (2000, 4000, 8000, 12000, 16000, 20000, 24000)})
show("按步 loop-dense24", {k: round(v["loop_minus_dense24"], 4) for k, v in scratch["by_step"].items() if k in (2000, 4000, 8000, 12000, 16000, 20000, 24000)})
