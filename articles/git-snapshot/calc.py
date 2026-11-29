#!/usr/bin/env python3
"""git 快照一篇里引用的每个数,都在这里算一遍。输出 bench/calc_summary.json,图和正文都从它读。

量的是一台 Linux 服务器(型号和 git 版本记在结果的 env 里)上的 git 命令行。
实测数据在 bench/results/ 里,由 bench/ 下的四个脚本生成:
  tiny.json     小仓库里的演示(bench_tiny.py):对象图,改一个文件新增几个对象,内容相同哈希相同,手算哈希,哈希链
  naive.json    朴素的做法对上 git(bench_naive.py):复制整个目录,补丁链
  real.json     git 自己的仓库(bench_real.py):对象数,表里的条目,每个提交新增的对象,fsck
  status.json   大树上的暂存区(bench_status.py):add 和 status 的耗时
哈希类的数字只取决于内容,在哪台机器上跑都一样;耗时的数字只在 env 记的那台机器上成立。
运行:python3 calc.py
"""
from __future__ import annotations

import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "bench", "results")


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def q(sorted_vals, p):
    """分位数:取排好序后第 p 比例的那个(不插值)。"""
    return sorted_vals[min(len(sorted_vals) - 1, int(p * len(sorted_vals)))]


tiny, naive, real, status = load("tiny.json"), load("naive.json"), load("real.json"), load("status.json")

out = {"env": {"real": real["env"], "naive": naive["env"], "status": status["env"], "tiny": tiny["env"]},
       "repo": real["repo"]}

# ---- 1. 小仓库 -------------------------------------------------------------------------------------
g, c, r, s = tiny["object_graph"], tiny["change_one"], tiny["rename_only"], tiny["same_content"]
ch = tiny["hash_chain"]
depth = tiny["depth"]
out["tiny"] = {
    "graph": {"objects": g["objects_by_type"], "root_tree": g["root_tree"], "commit": g["commit"],
              "src_tree": g["src_tree"], "docs_tree": g["docs_tree"], "blobs": g["blobs"],
              "root_tree_text": g["root_tree_text"], "root_tree_raw_hex": g["root_tree_raw_hex"],
              "root_tree_bytes": g["root_tree_bytes"], "commit_text": g["commit_text"]},
    "change_one": {"new": c["by_type"], "after": c["after"], "same_as_before": c["same_as_before"]},
    "rename_only": r["by_type"],
    "depth": [(d["depth"], d["total"], d["blob"], d["tree"], d["commit"]) for d in depth],
    "depth_formula_ok": all(d["total"] == d["depth"] + 2 for d in depth),
    "same": {"blobs_equal": s["blobs_equal"], "src_tree_equal": s["src_tree_equal"],
             "doc_tree_equal": s["doc_tree_equal_to_docs_tree"], "root_tree_equal": s["root_tree_equal"],
             "src_tree_changed": s["src_tree_changed"], "twice": s["twice"]},
    "hand": tiny["hand_hash"],
    "chain": {k: ch[k] for k in ("n", "rewritten_index", "rewritten_message", "plumbing_reproduces", "n_changed",
                                 "changed_from", "tip_tree_old", "tip_tree_new", "push_rejected_returncode",
                                 "push_rejected_stderr", "force_push_head_on_origin", "old", "new")},
    "branch": tiny["branch_files"],
}

# ---- 2. 复制整个目录 ----------------------------------------------------------------------------------
cp, fc = naive["copy_tree"], naive["find_change"]
rows = real["per_commit"]["rows"]
mean_tree_bytes = statistics.mean(r["bytes"] for r in rows)
tc = sorted(cp["t_copy_each"])
out["copy"] = {
    "head_files": cp["files"], "head_bytes": cp["bytes"],
    "n_commits": cp["n_commits"], "copy_bytes": cp["copy_bytes"],
    "t_copy_each_median": tc[len(tc) // 2], "t_cp_worktree": statistics.median(cp["t_cp_worktree"]),
    "git_objects": cp["git_objects_for_these_commits"], "git_by_type": cp["git_objects_by_type"],
    "git_bytes_uncompressed": cp["git_bytes_uncompressed"], "git_bytes_on_disk": cp["git_bytes_on_disk"],
    "copy_over_git_on_disk": cp["copy_bytes"] / cp["git_bytes_on_disk"],
    "copy_over_git_uncompressed": cp["copy_bytes"] / cp["git_bytes_uncompressed"],
    "commits_in_history": cp["commits_in_history"], "git_dir_bytes": cp["git_dir_bytes"],
    "mean_tree_bytes": mean_tree_bytes,
    "copy_all_history": mean_tree_bytes * cp["commits_in_history"],
    "copy_all_history_over_git_dir": mean_tree_bytes * cp["commits_in_history"] / cp["git_dir_bytes"],
}
out["find"] = {
    "tag_a": fc["tag_a"], "tag_b": fc["tag_b"], "files": fc["files"],
    "diff_rq_ms": statistics.median(fc["diff_rq_seconds"]) * 1e3, "diff_rq_lines": fc["diff_rq_lines"],
    "git_diff_ms": statistics.median(fc["git_diff_seconds"]) * 1e3, "git_diff_tree_ms": statistics.median(fc["git_diff_tree_seconds"]) * 1e3,
    "git_changed_files": fc["git_changed_files"], "top_level": fc["top_level"],
    "diff_over_git": statistics.median(fc["diff_rq_seconds"]) / statistics.median(fc["git_diff_seconds"]),
}

# ---- 3. 补丁链 ----------------------------------------------------------------------------------------
pc = naive["patch_chain"]
out["chain"] = {
    **{k: pc[k] for k in ("path", "n", "lines_last", "full_bytes", "delta_bytes", "delta_count", "max_delta_bytes",
                          "git_loose_bytes", "git_pack_bytes", "git_pack_objects", "git_pack_blobs", "git_pack_deltas",
                          "git_lookup_by_rev_median_us", "git_lookup_by_rev_p90_us", "git_lookup_by_sha_median_us",
                          "corrupt_index", "chain_lines_wrong_next", "chain_lines_wrong_at_end",
                          "git_cat_file_returncode", "git_cat_file_stderr",
                          "git_fsck_returncode", "git_fsck_lines")},
    "forward_last_ms": pc["t_forward_last"] * 1e3, "forward_half_ms": pc["t_forward_half"] * 1e3,
    "backward_first_ms": pc["t_backward_first"] * 1e3, "backward_half_ms": pc["t_backward_half"] * 1e3,
    "full_over_delta": pc["full_bytes"] / pc["delta_bytes"], "full_over_pack": pc["full_bytes"] / pc["git_pack_bytes"],
    "delta_per_version": pc["delta_bytes"] / pc["delta_count"],
    "forward_over_git": pc["t_forward_last"] / (pc["git_lookup_by_rev_median_us"] / 1e6),
    "backward_over_git": pc["t_backward_first"] / (pc["git_lookup_by_rev_median_us"] / 1e6),
}

# ---- 4. 真实仓库 --------------------------------------------------------------------------------------
o, t, h = real["objects"], real["trees"], real["head_tree"]
unc = sum(o["bytes_uncompressed_by_type"].values())
disk = sum(o["bytes_on_disk_by_type"].values())
tot = sorted(r["total"] for r in rows)
bl = sorted(r["blob"] for r in rows)
tr = sorted(r["tree"] for r in rows)
n_obj = o["total"]
out["objects"] = {
    "by_type": o["by_type"], "total": n_obj, "n_delta": o["n_delta"], "delta_share": o["n_delta"] / n_obj,
    "uncompressed": unc, "on_disk": disk, "ratio": unc / disk,
    "uncompressed_by_type": o["bytes_uncompressed_by_type"], "on_disk_by_type": o["bytes_on_disk_by_type"],
    "pack_bytes": int(o["count_objects"]["size-pack:"]) * 1024,   # count-objects 报的单位是 KiB
    "per_commit": unc / real["repo"]["commits"],
}
out["trees"] = {
    "n_trees": t["n_trees"], "entries": t["entries"], "blob_entries": t["blob_entries"], "tree_entries": t["tree_entries"],
    "unique_blobs": t["unique_blob_targets"], "reuse": t["blob_entries"] / t["unique_blob_targets"],
    "entries_per_tree_median": t["entries_per_tree_median"], "entries_per_tree_max": t["entries_per_tree_max"],
    "unique_tree_targets": t["unique_tree_targets"], "root_trees": t["n_trees"] - t["unique_tree_targets"],
    "entries_per_commit": t["entries"] / real["repo"]["commits"],
}
out["head"] = h
out["per_commit"] = {
    "n_sampled": real["per_commit"]["n_sampled"], "non_merge_commits": real["per_commit"]["non_merge_commits"],
    "total_median": q(tot, 0.5), "total_p75": q(tot, 0.75), "total_p90": q(tot, 0.9), "total_max": tot[-1],
    "share_le_10": sum(1 for x in tot if x <= 10) / len(tot), "share_le_50": sum(1 for x in tot if x <= 50) / len(tot),
    "blob_median": q(bl, 0.5), "blob_p90": q(bl, 0.9), "blob_max": bl[-1],
    "tree_median": q(tr, 0.5), "tree_p90": q(tr, 0.9), "tree_max": tr[-1],
    "share_blob_le_3": sum(1 for x in bl if x <= 3) / len(bl),
    "mean_tree_bytes": mean_tree_bytes,
    "hist": {k: sum(1 for x in tot if x == k) for k in range(1, 61)},
}
out["fsck"] = real["fsck"]
out["abbrev"] = real["abbrev"]
# 生日问题: n 个对象里有两个恰好撞哈希的概率约 n(n-1)/2 除以 2^160; 撞到百万分之一要多少个对象
pairs = n_obj * (n_obj - 1) / 2
out["collision"] = {"objects": n_obj, "space": 2 ** 160, "prob": pairs / 2 ** 160,
                    "objects_for_1e-6": math.sqrt(2 * 2 ** 160 * 1e-6), "objects_for_1e-2": math.sqrt(2 * 2 ** 160 * 1e-2)}

# ---- 5. 暂存区 -----------------------------------------------------------------------------------------
a, ix, st, ho = status["add"], status["index"], status["status"], status["hash_only"]
out["status"] = {
    "files": a["files"], "bytes": a["bytes"], "add_s": a["seconds"], "add_mb_per_s": a["bytes"] / 1e6 / a["seconds"],
    "objects_written": a["objects_written"], "dedup_files": a["files"] - a["objects_written"], "object_bytes": a["object_bytes"],
    "commit_s": status["commit_seconds"], "index_entries": ix["entries"], "index_bytes": ix["index_file_bytes"],
    "index_bytes_per_entry": ix["index_file_bytes"] / ix["entries"], "write_tree_equals_head": ix["write_tree_equals_head"],
    "t_write_tree_ms": statistics.median(ix["t_write_tree"]) * 1e3,
    "ls_files": ix["ls_files_stage_head"][:3], "ls_tree": ix["ls_tree_head"][:3],
    "clean_ms": statistics.median(st["t_clean"]) * 1e3, "one_file_ms": statistics.median(st["t_one_file"]) * 1e3,
    "diff_stat_ms": statistics.median(st["t_diff_stat"]) * 1e3,
    "touch_s": st["t_after_touch"], "after_touch_ms": statistics.median(st["t_after_touch_again"]) * 1e3,
    "touch_over_clean": st["t_after_touch"] / statistics.median(st["t_clean"]),
    "touch_over_clean_ms": st["t_after_touch"] * 1e3,
    "hash_object_s": statistics.median(ho["t_hash_object"]), "hashlib_s": ho["t_hashlib"],
    "hash_object_mb_per_s": ho["bytes"] / 1e6 / statistics.median(ho["t_hash_object"]),
    "add_over_hash_object": a["seconds"] / statistics.median(ho["t_hash_object"]),
}

with open(os.path.join(HERE, "bench", "calc_summary.json"), "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)


def show(k, v):
    print("%-24s %s" % (k, json.dumps(v, ensure_ascii=False, default=str)[:420]))


M = lambda x: round(x / 1e6, 2)          # 字节 -> 百万字节
show("版本", out["repo"])
show("小仓库 对象数", out["tiny"]["graph"]["objects"])
show("改一个文件 新增", out["tiny"]["change_one"]["new"])
show("只改名 新增", out["tiny"]["rename_only"])
show("深度 d -> 新增", [(d, n) for d, n, *_ in out["tiny"]["depth"]])
show("内容相同", {k: v for k, v in out["tiny"]["same"].items() if k != "twice"})
show("同一棵树提交两次", {k: v for k, v in out["tiny"]["same"]["twice"].items() if k != "commit_text_b"})
show("手算哈希都相等", out["tiny"]["hand"]["all_equal"])
show("哈希链", {k: out["tiny"]["chain"][k] for k in ("n", "n_changed", "changed_from", "plumbing_reproduces", "push_rejected_returncode", "force_push_head_on_origin")})
show("分支文件", out["tiny"]["branch"])
c = out["copy"]
show("复制整个目录", {"一份": [c["head_files"], M(c["head_bytes"])], "n": c["n_commits"], "复制 n 份 GB": round(c["copy_bytes"] / 1e9, 2),
                  "导出每次 s": round(c["t_copy_each_median"], 3), "cp s": round(c["t_cp_worktree"], 3),
                  "git 对象": [c["git_objects"], c["git_by_type"]], "未压缩 MB": M(c["git_bytes_uncompressed"]), "盘上 MB": M(c["git_bytes_on_disk"]),
                  "倍数(盘上)": round(c["copy_over_git_on_disk"]), "历史提交": c["commits_in_history"], ".git MB": M(c["git_dir_bytes"]),
                  "每版平均 MB": M(c["mean_tree_bytes"]), "全历史复制 TB": round(c["copy_all_history"] / 1e12, 2), "倍数(.git)": round(c["copy_all_history_over_git_dir"])})
f = out["find"]
show("找改了什么", {"diff -rq ms": round(f["diff_rq_ms"], 1), "git diff ms": round(f["git_diff_ms"], 1), "diff-tree ms": round(f["git_diff_tree_ms"], 1),
                 "倍数": round(f["diff_over_git"], 1), "文件数": f["git_changed_files"], "顶层有几项": len(f["top_level"])})
c = out["chain"]
show("补丁链", {"n": c["n"], "全文 MB": M(c["full_bytes"]), "补丁 KB": round(c["delta_bytes"] / 1e3), "打包 KB": round(c["git_pack_bytes"] / 1e3), "散放 KB": round(c["git_loose_bytes"] / 1e3),
              "全文/补丁": round(c["full_over_delta"]), "全文/打包": round(c["full_over_pack"]), "每个补丁 B": round(c["delta_per_version"]), "增量对象": c["git_pack_deltas"],
              "推到最新 ms": round(c["forward_last_ms"], 2), "退到最旧 ms": round(c["backward_first_ms"], 2), "git 取一版 us": round(c["git_lookup_by_rev_median_us"]), "倍数": round(c["forward_over_git"]),
              "坏补丁之后那一版错了几行": c["chain_lines_wrong_next"], "最后一版错了几行": c["chain_lines_wrong_at_end"],
              "cat-file": c["git_cat_file_stderr"][:70], "fsck": c["git_fsck_lines"][:3]})
o = out["objects"]
show("对象", {"按类型": o["by_type"], "合计": o["total"], "增量": [o["n_delta"], round(o["delta_share"] * 100, 1)],
            "展开 MB": M(o["uncompressed"]), "盘上 MB": M(o["on_disk"]), "倍数": round(o["ratio"], 1),
            "展开按类型 MB": {k: M(v) for k, v in o["uncompressed_by_type"].items()}, "盘上按类型 MB": {k: M(v) for k, v in o["on_disk_by_type"].items()}})
t = out["trees"]
show("表", {"张数": t["n_trees"], "条目": t["entries"], "blob 条目": t["blob_entries"], "不同的 blob": t["unique_blobs"], "复用": round(t["reuse"], 1),
          "每棵树条目": [t["entries_per_tree_median"], t["entries_per_tree_max"]], "根树": t["root_trees"]})
show("最新一棵树", out["head"])
c = out["per_commit"]
show("每个提交新增", {"抽样": [c["n_sampled"], c["non_merge_commits"]], "中位数": c["total_median"], "p75": c["total_p75"], "p90": c["total_p90"], "最大": c["total_max"],
                   "<=10": round(c["share_le_10"] * 100), "<=50": round(c["share_le_50"] * 100), "blob": [c["blob_median"], c["blob_p90"], c["blob_max"]],
                   "tree": [c["tree_median"], c["tree_p90"], c["tree_max"]], "<=3 个文件": round(c["share_blob_le_3"] * 100)})
show("fsck", [round(out["fsck"]["seconds"], 1), out["fsck"]["returncode"], out["fsck"]["n_lines"], out["fsck"]["lines"][:2]])
show("缩写", out["abbrev"])
show("碰撞", {"p": "%.2e" % out["collision"]["prob"], "百万分之一要几个": "%.3g" % out["collision"]["objects_for_1e-6"], "百分之一": "%.3g" % out["collision"]["objects_for_1e-2"]})
s = out["status"]
show("暂存区", {"文件": s["files"], "add s": round(s["add_s"], 3), "MB/s": round(s["add_mb_per_s"]), "对象": s["objects_written"], "重复内容": s["dedup_files"],
             "对象 MB": M(s["object_bytes"]), "commit s": round(s["commit_s"], 3), "index KB": round(s["index_bytes"] / 1e3), "每条 B": round(s["index_bytes_per_entry"]),
             "write-tree==HEAD^{tree}": s["write_tree_equals_head"], "status 没改 ms": round(s["clean_ms"], 1), "改一个 ms": round(s["one_file_ms"], 1),
             "改 mtime 后 s": round(s["touch_s"], 3), "再来 ms": round(s["after_touch_ms"], 1), "倍数": round(s["touch_over_clean"]),
             "hash-object s": round(s["hash_object_s"], 3), "hashlib s": round(s["hashlib_s"], 3), "add/hash-object": round(s["add_over_hash_object"], 2)})
