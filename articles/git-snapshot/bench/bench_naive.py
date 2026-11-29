#!/usr/bin/env python3
"""朴素的做法对上 git 的办法。

  copy_tree    每次都把整个目录复制一份: 一份多大、要多久; 主干上连着 100 个提交, 复制 100 份是多少,
               git 为这 100 个提交新增了多少对象、多少字节
  find_change  两份目录之间改了什么: 逐个文件比(diff -rq), 对上 git diff --name-only
  patch_chain  一个文件的 N 个版本: 每版都存全文、存补丁链(从第一版往后推, 和从最新版往前退)、交给 git 打包,
               各占多少字节; 取最新、最旧、中间一版各要多久; 中间坏了一个字节会怎样
用法: python3 bench_naive.py <git 仓库路径> <输出 json> [<临时目录>] [<旧标签> <新标签>] [<文件的路径>]
"""
from __future__ import annotations

import difflib
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

from bench_common import Batch, T0, env_info, env_with, git, med, save, timed


def run(cmd, cwd=None, env=None):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def dir_bytes(path):
    return sum(os.lstat(os.path.join(d, f)).st_size for d, _, fs in os.walk(path) for f in fs)


def tree_size(repo, rev_, env):
    """这个版本一共多少个文件、多少字节。"""
    n = s = 0
    for line in git("ls-tree", "-r", "-l", rev_, cwd=repo, env=env).splitlines():
        size = line.split()[3]
        if size != "-":
            n += 1
            s += int(size)
    return n, s


def export(repo, rev_, dest, env):
    """把一个版本导出成一个普通目录。"""
    os.makedirs(dest)
    p1 = subprocess.Popen(["git", "archive", "--format=tar", rev_], cwd=repo, env=env, stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", dest], stdin=p1.stdout)
    p1.wait()



def apply_forward(lines, ops):
    """从上一版推到下一版。"""
    out, pos = [], 0
    for _, i1, i2, _, _, _, new in ops:
        out.extend(lines[pos:i1])
        out.extend(new)
        pos = i2
    out.extend(lines[pos:])
    return out


def apply_backward(lines, ops):
    """从下一版退回上一版。"""
    out, pos = [], 0
    for _, _, _, j1, j2, old, _ in ops:
        out.extend(lines[pos:j1])
        out.extend(old)
        pos = j2
    out.extend(lines[pos:])
    return out


def walk(versions, ops_list, forward, steps):
    cur = versions[0] if forward else versions[-1]
    rng = ops_list[:steps] if forward else ops_list[len(ops_list) - steps:][::-1]
    for ops in rng:
        cur = apply_forward(cur, ops) if forward else apply_backward(cur, ops)
    return cur


def main():
    repo = os.path.abspath(sys.argv[1])
    out_path = sys.argv[2]
    tmp = sys.argv[3] if len(sys.argv) > 3 else tempfile.mkdtemp(prefix="git-bench-naive-")
    tag_a = sys.argv[4] if len(sys.argv) > 4 else "v2.56.0"
    tag_b = sys.argv[5] if len(sys.argv) > 5 else "v2.56.1"
    path = sys.argv[6] if len(sys.argv) > 6 else "Makefile"
    keep = len(sys.argv) > 3
    os.makedirs(tmp, exist_ok=True)
    home = os.path.join(tmp, "home")
    os.makedirs(home, exist_ok=True)
    E = env_with(home=home)
    out = {"env": env_info(), "repo": {"head": git("rev-parse", "HEAD", cwd=repo, env=E).strip(),
                                       "describe": git("describe", "--tags", cwd=repo, env=E).strip()}}

    # ---- copy_tree -----------------------------------------------------------------------------------
    n_files, n_bytes = tree_size(repo, "HEAD", E)
    quick = os.environ.get("BENCH_QUICK") == "1"   # 只为调试: 数字不进文章
    commits = git("rev-list", "--first-parent", f"--max-count={20 if quick else 100}", "HEAD", cwd=repo, env=E).split()
    copies = os.path.join(tmp, "copies")
    t_copy, copy_bytes = [], 0
    for i, c in enumerate(commits):
        d = os.path.join(copies, f"{i:03d}")
        os.makedirs(d)
        t = time.perf_counter()
        p1 = subprocess.Popen(["git", "archive", "--format=tar", c], cwd=repo, env=E, stdout=subprocess.PIPE)
        p2 = subprocess.Popen(["tar", "-x", "-C", d], stdin=p1.stdout,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p1.stdout.close()
        p2.wait()
        p1.wait()
        t_copy.append(time.perf_counter() - t)
        copy_bytes += tree_size(repo, c, E)[1]
    shutil.rmtree(copies)

    # 用 cp 再量一次: 先导出一份, 再整份复制三遍
    work = os.path.join(tmp, "worktree")
    export(repo, "HEAD", work, E)

    def cp_once():
        dst = work + ".copy"
        shutil.copytree(work, dst, copy_function=shutil.copy2)
        shutil.rmtree(dst)

    _, t_cp = timed(cp_once, repeat=3)
    git_dir_bytes = dir_bytes(os.path.join(repo, ".git"))
    new_objs = git("rev-list", "--objects", "--no-object-names", commits[0], f"^{commits[-1]}~1",
                   cwd=repo, env=E).split()
    chk = git("cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize) %(objectsize:disk)",
              cwd=repo, env=E, inp="\n".join(new_objs))
    kinds, new_bytes, new_disk = {}, 0, 0
    for line in chk.splitlines():
        _, t, s, d = line.split()
        kinds[t] = kinds.get(t, 0) + 1
        new_bytes += int(s)
        new_disk += int(d)
    out["copy_tree"] = {
        "files": n_files, "bytes": n_bytes,
        "n_commits": len(commits), "copy_bytes": copy_bytes,
        "t_copy_each": t_copy, "t_copy_total": sum(t_copy), "t_cp_worktree": t_cp,
        "git_objects_for_these_commits": len(new_objs), "git_objects_by_type": kinds,
        "git_bytes_uncompressed": new_bytes, "git_bytes_on_disk": new_disk,
        "commits_in_history": int(git("rev-list", "--count", "HEAD", cwd=repo, env=E).strip()),
        "git_dir_bytes": git_dir_bytes,
    }
    print("copy_tree done")

    # ---- find_change ---------------------------------------------------------------------------------
    a, b = os.path.join(tmp, "A"), os.path.join(tmp, "B")
    export(repo, tag_a, a, E)
    export(repo, tag_b, b, E)
    _, t_diff = timed(lambda: run(["diff", "-rq", a, b]), repeat=5)
    _, so, _ = run(["diff", "-rq", a, b])
    _, t_git = timed(lambda: run(["git", "diff", "--name-only", tag_a, tag_b], cwd=repo, env=E), repeat=5)
    _, t_tree = timed(lambda: run(["git", "diff-tree", "-r", "--name-only", tag_a, tag_b], cwd=repo, env=E), repeat=5)
    changed = run(["git", "diff", "--name-only", tag_a, tag_b], cwd=repo, env=E)[1].splitlines()
    top = []
    for line in run(["git", "diff-tree", tag_a, tag_b], cwd=repo, env=E)[1].splitlines()[1:]:
        meta, name = line.split("\t", 1)
        top.append({"path": name, "status": meta.split()[-1]})
    shutil.rmtree(a)
    shutil.rmtree(b)
    out["find_change"] = {
        "tag_a": tag_a, "tag_b": tag_b, "files": n_files,
        "diff_rq_seconds": t_diff, "diff_rq_lines": len([l for l in so.splitlines() if l.strip()]),
        "git_diff_seconds": t_git, "git_diff_tree_seconds": t_tree, "git_changed_files": len(changed),
        "top_level": top,
    }
    print("find_change done")

    # ---- patch_chain ---------------------------------------------------------------------------------
    revs = git("log", "--first-parent", "--reverse", "--format=%H", "--", path, cwd=repo, env=E).split()
    batch = Batch(repo, E)
    if quick:
        revs = revs[:300]
    blobs = [batch.read(f"{c}:{path}")[1] for c in revs]
    n = len(blobs)
    lines = [v.splitlines(keepends=True) for v in blobs]
    full_bytes = sum(len(v) for v in blobs)
    t0 = time.perf_counter()
    ops_list = []
    for i in range(1, n):
        sm = difflib.SequenceMatcher(None, lines[i - 1], lines[i], autojunk=False)
        ops_list.append([(tag, i1, i2, j1, j2, lines[i - 1][i1:i2], lines[i][j1:j2])
                         for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"])
    t_diff = time.perf_counter() - t0

    def ops_bytes(ops):
        return sum(20 + sum(len(x) for x in old) + sum(len(x) for x in new)
                   for _, _, _, _, _, old, new in ops)

    delta_bytes = [ops_bytes(o) for o in ops_list]
    ok_fwd = walk(lines, ops_list, True, n - 1) == lines[-1]
    ok_bwd = walk(lines, ops_list, False, n - 1) == lines[0]
    half = n // 2
    _, t_fwd_last = timed(lambda: walk(lines, ops_list, True, n - 1), repeat=3)
    _, t_fwd_half = timed(lambda: walk(lines, ops_list, True, half), repeat=3)
    _, t_bwd_first = timed(lambda: walk(lines, ops_list, False, n - 1), repeat=3)
    _, t_bwd_half = timed(lambda: walk(lines, ops_list, False, half), repeat=3)
    rnd = random.Random(20261129)
    idx = [rnd.randrange(n) for _ in range(400)]
    blob_shas = [batch.read(f"{revs[k]}:{path}")[0] for k in idx]
    t_git_rev = [batch.read(f"{revs[k]}:{path}")[2] for k in idx]
    t_git_blob = [batch.read(blob_shas[k])[2] for k in range(len(idx))]

    # 交给 git: N 个版本各做一次提交, 让它们都能被找到
    mini = os.path.join(tmp, "mini")
    os.makedirs(mini)
    git("init", "-q", "-b", "main", cwd=mini, env=E)
    vdir = os.path.join(tmp, "versions")
    os.makedirs(vdir)
    names = []
    for i, v in enumerate(blobs):
        p = os.path.join(vdir, f"{i:04d}")
        with open(p, "wb") as f:
            f.write(v)
        names.append(p)
    shas = git("hash-object", "-w", "--no-filters", "--stdin-paths", cwd=mini, env=E,
               inp="\n".join(names)).split()
    prev = None
    for i, s in enumerate(shas):
        git("update-index", "--add", "--cacheinfo", f"100644,{s},{path}", cwd=mini, env=E)
        tree = git("write-tree", cwd=mini, env=E).strip()
        prev = git("commit-tree", tree, *(["-p", prev] if prev else []), "-m", f"v{i}",
                   cwd=mini, env=env_with(T0 + i, home)).strip()
    git("update-ref", "refs/heads/main", prev, cwd=mini, env=E)
    loose_bytes = dir_bytes(os.path.join(mini, ".git", "objects"))

    # 坏了一点会怎样 ------------------------------------------------------------------------------------
    # 补丁链: 从中间开始, 找第一个"有新内容要换上去"的补丁, 把它换上去的第一行改掉
    k = n // 2
    while k < n - 1 and not any(new for _, _, _, _, _, _, new in ops_list[k]):
        k += 1
    bad = [list(o) for o in ops_list]
    for j, (tag, i1, i2, j1, j2, old, new) in enumerate(bad[k]):
        if new:
            bad[k][j] = (tag, i1, i2, j1, j2, old, [new[0].rstrip(b"\n") + b" # corrupted\n"] + list(new[1:]))
            break

    def how_wrong(got, truth):
        return abs(len(got) - len(truth)) + sum(1 for x, y in zip(got, truth) if x != y)

    nxt = walk(lines, bad, True, k + 1)    # 坏补丁刚用上的那一版
    end = walk(lines, bad, True, n - 1)    # 一路推到最后一版
    wrong_next, wrong_end = how_wrong(nxt, lines[k + 1]), how_wrong(end, lines[-1])
    # git: 把中间那个版本的对象文件改掉一个字节, 再读
    victim = shas[k]
    vpath = os.path.join(mini, ".git", "objects", victim[:2], victim[2:])
    with open(vpath, "rb") as f:
        orig = f.read()
    patched = bytearray(orig)
    patched[len(patched) // 2] ^= 0x01
    os.chmod(vpath, 0o644)   # git 把对象文件写成只读, 先改权限
    with open(vpath, "wb") as f:
        f.write(patched)
    rc1, _, se1 = run(["git", "cat-file", "-p", victim], cwd=mini, env=E)
    rc2, so2, se2 = run(["git", "fsck", "--no-progress", "--no-dangling"], cwd=mini, env=E)
    with open(vpath, "wb") as f:
        f.write(orig)
    os.chmod(vpath, 0o444)

    t_gc = time.perf_counter()
    git("gc", "-q", cwd=mini, env=E)
    t_gc = time.perf_counter() - t_gc
    packdir = os.path.join(mini, ".git", "objects", "pack")
    pack_bytes = sum(os.path.getsize(os.path.join(packdir, f)) for f in os.listdir(packdir) if f.endswith(".pack"))
    packed = git("cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype) %(objectsize:disk) %(deltabase)",
                 cwd=mini, env=E).splitlines()
    n_delta = sum(1 for l in packed if l.split()[3] not in ("0" * 40, "0" * 64))
    n_blobs = sum(1 for l in packed if l.split()[1] == "blob")
    batch.close()

    out["patch_chain"] = {
        "path": path, "n": n, "first_commit": revs[0], "last_commit": revs[-1],
        "lines_last": len(lines[-1]), "full_bytes": full_bytes,
        "delta_bytes": sum(delta_bytes), "delta_count": len(delta_bytes), "max_delta_bytes": max(delta_bytes),
        "t_make_deltas": t_diff, "forward_ok": ok_fwd, "backward_ok": ok_bwd,
        "t_forward_last": med(t_fwd_last), "t_forward_half": med(t_fwd_half),
        "t_backward_first": med(t_bwd_first), "t_backward_half": med(t_bwd_half),
        "git_lookup_by_rev_median_us": med(t_git_rev) * 1e6,
        "git_lookup_by_rev_p90_us": sorted(t_git_rev)[int(0.9 * len(t_git_rev))] * 1e6,
        "git_lookup_by_sha_median_us": med(t_git_blob) * 1e6,
        "git_loose_bytes": loose_bytes, "git_pack_bytes": pack_bytes, "git_pack_objects": len(packed),
        "git_pack_blobs": n_blobs, "git_pack_deltas": n_delta, "t_gc": t_gc,
        "corrupt_index": k, "chain_lines_wrong_next": wrong_next, "chain_lines_wrong_at_end": wrong_end,
        "chain_error_raised": False,
        "git_cat_file_returncode": rc1, "git_cat_file_stderr": se1.strip(),
        "git_fsck_returncode": rc2, "git_fsck_lines": [l for l in (so2 + se2).splitlines() if l.strip()][:6],
    }
    print("patch_chain done")

    save(out_path, out)
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        for d in ("mini", "versions", "worktree"):
            shutil.rmtree(os.path.join(tmp, d), ignore_errors=True)


if __name__ == "__main__":
    main()
