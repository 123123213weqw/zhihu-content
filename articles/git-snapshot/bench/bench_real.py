#!/usr/bin/env python3
"""git 自己的仓库的数字。

  objects     一共多少对象, 按类型; 全部展开是多少字节, 盘上实际占多少; 多少对象是按增量存的
  trees       所有树里一共有多少条目, 指向多少个不同的对象(同一份文件内容平均被多少棵树引用); 每棵树多少条目
  head_tree   最新一棵树: 多少个文件, 多少张表, 最深几层
  per_commit  从全部非合并提交里抽样, 每个提交给仓库带来多少个新对象, 那一版整个目录有多大
  fsck        git fsck --full 跑一遍要多久, 说了什么
  abbrev      哈希缩写成几位
用法: python3 bench_real.py <仓库路径> <输出 json> [抽样数]
"""
from __future__ import annotations

import collections
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from bench_common import Batch, env_info, env_with, git, save


def run(cmd, cwd=None, env=None):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def parse_tree(body):
    """树对象的内容: 一条条"权限 空格 名字 \\0 20 字节哈希"挨着排。"""
    i = 0
    while i < len(body):
        sp = body.index(b" ", i)
        nul = body.index(b"\0", sp)
        yield body[i:sp], body[sp + 1:nul], body[nul + 1:nul + 21].hex()
        i = nul + 21


def main():
    repo = os.path.abspath(sys.argv[1])
    out_path = sys.argv[2]
    nsample = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
    home = tempfile.mkdtemp(prefix="git-bench-home-")
    E = env_with(home=home)
    out = {"env": env_info()}
    out["repo"] = {
        "head": git("rev-parse", "HEAD", cwd=repo, env=E).strip(),
        "describe": git("describe", "--tags", cwd=repo, env=E).strip(),
        "commits": int(git("rev-list", "--count", "HEAD", cwd=repo, env=E).strip()),
        "merges": int(git("rev-list", "--merges", "--count", "HEAD", cwd=repo, env=E).strip()),
        "tags": len(git("tag", cwd=repo, env=E).split()),
        "first_commit_date": git("log", "--reverse", "--format=%ad", "--date=short", cwd=repo, env=E).splitlines()[0],
        "head_date": git("log", "-1", "--format=%ad", "--date=short", cwd=repo, env=E).strip(),
    }

    # ---- objects -------------------------------------------------------------------------------------
    t = time.perf_counter()
    info = git("cat-file", "--batch-all-objects",
               "--batch-check=%(objectname) %(objecttype) %(objectsize) %(objectsize:disk) %(deltabase)",
               cwd=repo, env=E)
    t_scan = time.perf_counter() - t
    kinds, size_sum, disk_sum, n_delta = collections.Counter(), collections.Counter(), collections.Counter(), 0
    types, blob_size = {}, {}
    for line in info.splitlines():
        sha, ty, size, disk, base = line.split()
        types[sha] = ty
        kinds[ty] += 1
        size_sum[ty] += int(size)
        disk_sum[ty] += int(disk)
        if base.strip("0") != "" and int(disk) > 0:
            n_delta += 1
        if ty == "blob":
            blob_size[sha] = int(size)
    del info
    cnt = dict(l.split(" ", 1) for l in git("count-objects", "-v", cwd=repo, env=E).splitlines())
    out["objects"] = {
        "by_type": dict(kinds), "total": sum(kinds.values()),
        "bytes_uncompressed_by_type": dict(size_sum), "bytes_on_disk_by_type": dict(disk_sum),
        "n_delta": n_delta, "t_scan": t_scan, "count_objects": {k: v.strip() for k, v in cnt.items()},
    }
    print("objects done")

    # ---- trees: 所有的表里, 条目和被指的对象 ------------------------------------------------------------
    batch = Batch(repo, E)
    n_entries = n_blob = n_tree = n_gitlink = 0
    blob_targets, tree_targets = set(), set()
    per_tree = []
    t = time.perf_counter()
    for sha, ty in types.items():
        if ty != "tree":
            continue
        body = batch.read(sha)[1]
        for mode, _, oid in parse_tree(body):
            n_entries += 1
            if mode == b"40000":
                n_tree += 1
                tree_targets.add(oid)
            elif mode == b"160000":
                n_gitlink += 1          # 指向别的仓库里的提交, 这里没有那个对象
            else:
                n_blob += 1
                blob_targets.add(oid)
        per_tree.append(n_entries)
    per_tree = [b - a for a, b in zip([0] + per_tree, per_tree)]
    t_trees = time.perf_counter() - t
    per_tree.sort()
    out["trees"] = {
        "n_trees": len(per_tree), "entries": n_entries, "blob_entries": n_blob, "tree_entries": n_tree,
        "gitlink_entries": n_gitlink, "unique_blob_targets": len(blob_targets), "unique_tree_targets": len(tree_targets),
        "empty_trees": sum(1 for x in per_tree if x == 0),
        "entries_per_tree_median": statistics.median(per_tree), "entries_per_tree_max": per_tree[-1],
        "t_scan": t_trees,
    }
    print("trees done")

    # ---- head_tree: 最新那棵树 --------------------------------------------------------------------------
    root = git("rev-parse", "HEAD^{tree}", cwd=repo, env=E).strip()
    frontier, files, ntrees, max_depth, head_bytes = [(root, 1)], 0, 0, 1, 0
    while frontier:
        sha, depth = frontier.pop()
        ntrees += 1
        for mode, _, oid in parse_tree(batch.read(sha)[1]):
            if mode == b"40000":
                frontier.append((oid, depth + 1))
                max_depth = max(max_depth, depth + 1)
            elif mode != b"160000":
                files += 1
                head_bytes += blob_size.get(oid, 0)
    batch.close()
    out["head_tree"] = {"root": root, "files": files, "trees": ntrees, "max_depth": max_depth, "bytes": head_bytes}
    print("head_tree done")

    # ---- per_commit: 抽样 -------------------------------------------------------------------------------
    fp = git("rev-list", "--no-merges", "HEAD", cwd=repo, env=E).split()   # 从新到旧, 隔一段抽一个
    step = max(1, len(fp) // nsample)
    sampled = fp[::step][:nsample]
    rows = []
    for c in sampled:
        objs = git("rev-list", "--objects", "--no-object-names", c, f"^{c}^", cwd=repo, env=E).split()
        cnt = collections.Counter(types[o] for o in objs)
        nf = nb = 0
        for line in git("ls-tree", "-r", "-l", c, cwd=repo, env=E).splitlines():
            if line.split()[3] != "-":
                nf += 1
                nb += int(line.split()[3])
        rows.append({"commit": c, "blob": cnt["blob"], "tree": cnt["tree"], "total": len(objs), "files": nf, "bytes": nb})
    out["per_commit"] = {"non_merge_commits": len(fp), "n_sampled": len(rows), "rows": rows}
    print("per_commit done")

    # ---- fsck ------------------------------------------------------------------------------------------
    t = time.perf_counter()
    rc, so, se = run(["git", "fsck", "--full"], cwd=repo, env=E)
    t_fsck = time.perf_counter() - t
    said = [l for l in (so + se).splitlines() if l.strip() and not l.startswith("Checking")]
    out["fsck"] = {"seconds": t_fsck, "returncode": rc, "n_lines": len(said), "lines": said[:6]}
    print("fsck done")

    # ---- abbrev ----------------------------------------------------------------------------------------
    short = git("rev-parse", "--short", "HEAD", cwd=repo, env=E).strip()
    out["abbrev"] = {"short": short, "length": len(short),
                     "core_abbrev": git("config", "--get", "core.abbrev", cwd=repo, env=E, check=False).strip()}
    shutil.rmtree(home, ignore_errors=True)
    save(out_path, out)


if __name__ == "__main__":
    main()
