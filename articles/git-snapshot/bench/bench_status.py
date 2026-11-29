#!/usr/bin/env python3
"""一棵大树上的暂存区(index)。

git add 把每个文件的内容算成哈希, 在暂存区里记下"路径 -> 哈希", 顺便记下文件的大小和修改时间。
之后的 git status 先比这些状态: 没变的文件不用重新读内容; 变了的才重新算哈希。

  add        空仓库里 git add -A: 多久, 写了多少对象; git commit: 多久
  index      git ls-files --stage 的前几行(路径 -> 哈希), git ls-tree 的前几行; write-tree 和 HEAD^{tree} 是不是同一个
  status     什么都没改时 git status 多久; 改了一个文件多久
  touch      把所有文件的修改时间都改了(内容不变): git status 多久, 再来一次多久
  hash_only  只算哈希不写对象: git hash-object 一次算完所有文件; Python 的 hashlib 算同样的东西
用法: python3 bench_status.py <仓库路径> <输出 json> [<临时目录>]
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time

from bench_common import env_info, env_with, git, med, save, timed


def dir_bytes(path):
    return sum(os.lstat(os.path.join(d, f)).st_size for d, _, fs in os.walk(path) for f in fs)


def main():
    repo = os.path.abspath(sys.argv[1])
    out_path = sys.argv[2]
    tmp = sys.argv[3] if len(sys.argv) > 3 else tempfile.mkdtemp(prefix="git-bench-status-")
    home = os.path.join(tmp, "home")
    os.makedirs(home, exist_ok=True)
    E = env_with(home=home)
    out = {"env": env_info(), "head": git("rev-parse", "HEAD", cwd=repo, env=E).strip()}

    # 导出最新一版, 放进一个空仓库
    work = os.path.join(tmp, "work")
    os.makedirs(work)
    p1 = subprocess.Popen(["git", "archive", "--format=tar", "HEAD"], cwd=repo, env=E, stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", work], stdin=p1.stdout)
    p1.wait()
    git("init", "-q", "-b", "main", cwd=work, env=E)
    files = []
    for d, dns, fs in os.walk(work):
        if ".git" in dns:
            dns.remove(".git")
        files += [os.path.join(d, f) for f in fs]
    n_files = len(files)
    n_bytes = sum(os.lstat(f).st_size for f in files)
    G = lambda *a: git(*a, cwd=work, env=E)
    st = lambda *a: subprocess.run(["git", *a], cwd=work, env=E, capture_output=True)

    _, t_add = timed(lambda: G("add", "-A"))
    out["add"] = {
        "files": n_files, "bytes": n_bytes, "seconds": t_add[0],
        "objects_written": int(G("count-objects", "-v").split("count:")[1].split()[0]),
        "object_bytes": dir_bytes(os.path.join(work, ".git", "objects")),
    }
    _, t_commit = timed(lambda: G("commit", "-q", "-m", "base"))
    out["commit_seconds"] = t_commit[0]

    ls_files = G("ls-files", "--stage").splitlines()
    ls_tree = G("ls-tree", "-r", "HEAD").splitlines()
    head_tree = G("rev-parse", "HEAD^{tree}").strip()
    _, t_write = timed(lambda: G("write-tree"), repeat=5)
    written = G("write-tree").strip()
    out["index"] = {
        "entries": len(ls_files), "ls_files_stage_head": ls_files[:4], "ls_tree_head": ls_tree[:4],
        "index_file_bytes": os.path.getsize(os.path.join(work, ".git", "index")),
        "write_tree_equals_head": written == head_tree, "head_tree": head_tree,
        "t_write_tree": t_write,
    }

    _, t_clean = timed(lambda: st("status"), repeat=9)
    victim = files[len(files) // 2]
    with open(victim, "ab") as f:
        f.write(b"\n# one line\n")
    _, t_one = timed(lambda: st("status"), repeat=9)
    _, t_diff = timed(lambda: st("diff", "--stat"), repeat=5)
    with open(victim, "rb") as f:
        content = f.read()
    with open(victim, "wb") as f:
        f.write(content[:-len(b"\n# one line\n")])
    G("status")

    # 改所有文件的修改时间, 内容不动
    old = time.time() - 3600   # 改成一个更早的时间; 改成比暂存区还新的时间, git 会每次都重新算(见下面的注)
    for f in files:
        os.utime(f, (old, old))
    _, t_touch = timed(lambda: st("status"))
    _, t_after = timed(lambda: st("status"), repeat=5)
    out["status"] = {
        "t_clean": t_clean, "t_one_file": t_one, "t_diff_stat": t_diff,
        "t_after_touch": t_touch[0], "t_after_touch_again": t_after,
    }

    # 只算哈希
    names = os.path.join(tmp, "names")
    with open(names, "w") as f:
        f.write("\n".join(os.path.relpath(p, work) for p in files) + "\n")
    _, t_ho = timed(lambda: subprocess.run(["git", "hash-object", "--no-filters", "--stdin-paths"], cwd=work, env=E,
                                            stdin=open(names, "rb"), capture_output=True, check=True), repeat=3)
    t = time.perf_counter()
    n = 0
    for p in files:
        with open(p, "rb") as f:
            b = f.read()
        hashlib.sha1(b"blob %d\0" % len(b) + b).digest()
        n += len(b)
    t_py = time.perf_counter() - t
    out["hash_only"] = {"t_hash_object": t_ho, "t_hashlib": t_py, "bytes": n}

    save(out_path, out)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
