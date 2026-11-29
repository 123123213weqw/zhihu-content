#!/usr/bin/env python3
"""小仓库里的演示。身份和时间写死, 所以文件、树、提交的哈希每次跑都一样。

  object_graph  四个文件, 一次提交, 列出 blob、tree、commit 各是什么
  change_one    改一个文件, 新增了哪几个对象; 只改名不改内容, 新增了几个
  depth         文件放在第 d 层目录下, 改它一次新增几个对象
  same_content  另一个仓库里放同样的内容, 哈希是不是一样; 同一棵树提交两次
  hand_hash     用 hashlib 对"类型 长度\\0 + 内容"算 SHA-1, 和 git 算的比
  hash_chain    20 个提交, 改掉第 10 个的说明, 后面哪些提交的哈希变了; 再 push 一次
  branch_files  .git/HEAD 和 .git/refs/heads/main 里是什么
用法: python3 bench_tiny.py <输出 json> [<临时目录>]
"""
from __future__ import annotations

import collections
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

from bench_common import T0, env_info, env_with, git, save, objects_of

FILES = {
    "README.md": "# demo\n",
    "src/main.py": "from util import add\n\nprint(add(2, 3))\n",
    "src/util.py": "def add(a, b):\n    return a + b\n",
    "docs/guide.md": "# guide\n\nhow to run\n",
}
UTIL2 = "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n    return a + b\n"


def init_repo(path, home):
    os.makedirs(path)
    git("init", "-q", "-b", "main", cwd=path, env=env_with(home=home))


def write_files(repo, files):
    for rel, text in files.items():
        p = os.path.join(repo, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)


def commit_all(repo, home, ts, msg):
    git("add", "-A", cwd=repo, env=env_with(home=home))
    git("commit", "-q", "-m", msg, cwd=repo, env=env_with(ts, home))
    return git("rev-parse", "HEAD", cwd=repo, env=env_with(home=home)).strip()


def rev(repo, home, what):
    return git("rev-parse", what, cwd=repo, env=env_with(home=home)).strip()


def raw_hex(repo, home, what, nbytes=64):
    raw = git("cat-file", "tree", what, cwd=repo, env=env_with(home=home), binary=True)
    return " ".join(f"{b:02x}" for b in raw[:nbytes])


def by_type(objs, shas):
    c = collections.Counter(objs[s] for s in shas)
    return {"blob": c.get("blob", 0), "tree": c.get("tree", 0), "commit": c.get("commit", 0),
            "tag": c.get("tag", 0), "total": len(shas)}


def main():
    out_path = sys.argv[1]
    tmp = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp(prefix="git-bench-tiny-")
    keep = len(sys.argv) > 2
    home = os.path.join(tmp, "home")
    os.makedirs(home, exist_ok=True)
    out = {"env": env_info()}

    # ---- object_graph: 四个文件, 一次提交 -------------------------------------------------------
    repo = os.path.join(tmp, "repo1")
    init_repo(repo, home)
    E = env_with(home=home)
    write_files(repo, FILES)
    c1 = commit_all(repo, home, T0, "first")
    objs = objects_of(repo, E)
    first = {
        "commit": c1,
        "root_tree": rev(repo, home, "HEAD^{tree}"),
        "src_tree": rev(repo, home, "HEAD:src"),
        "docs_tree": rev(repo, home, "HEAD:docs"),
        "blobs": {p: rev(repo, home, f"HEAD:{p}") for p in FILES},
    }
    out["object_graph"] = {
        **first,
        "root_tree_text": git("cat-file", "-p", "HEAD^{tree}", cwd=repo, env=E).rstrip("\n"),
        "src_tree_text": git("cat-file", "-p", "HEAD:src", cwd=repo, env=E).rstrip("\n"),
        "root_tree_raw_hex": raw_hex(repo, home, "HEAD^{tree}"),
        "root_tree_bytes": len(git("cat-file", "tree", "HEAD^{tree}", cwd=repo, env=E, binary=True)),
        "commit_text": git("cat-file", "commit", "HEAD", cwd=repo, env=E).rstrip("\n"),
        "objects_by_type": by_type(objs, objs),
    }

    # ---- change_one: 改 src/util.py -------------------------------------------------------------
    write_files(repo, {"src/util.py": UTIL2})
    c2 = commit_all(repo, home, T0 + 60, "second")
    objs2 = objects_of(repo, E)
    new = sorted(set(objs2) - set(objs))
    after = {
        "commit": c2,
        "root_tree": rev(repo, home, "HEAD^{tree}"),
        "src_tree": rev(repo, home, "HEAD:src"),
        "docs_tree": rev(repo, home, "HEAD:docs"),
        "blobs": {p: rev(repo, home, f"HEAD:{p}") for p in FILES},
    }
    out["change_one"] = {
        "new_objects": [{"sha": h, "type": objs2[h]} for h in new],
        "by_type": by_type(objs2, new),
        "removed": sorted(set(objs) - set(objs2)),
        "after": after,
        "same_as_before": {
            "docs_tree": after["docs_tree"] == first["docs_tree"],
            "README.md": after["blobs"]["README.md"] == first["blobs"]["README.md"],
            "src/main.py": after["blobs"]["src/main.py"] == first["blobs"]["src/main.py"],
            "src_tree": after["src_tree"] == first["src_tree"],
            "root_tree": after["root_tree"] == first["root_tree"],
        },
    }

    # 只改名, 不改内容
    git("mv", "src/util.py", "src/helper.py", cwd=repo, env=E)
    c3 = commit_all(repo, home, T0 + 120, "rename only")
    objs3 = objects_of(repo, E)
    new3 = sorted(set(objs3) - set(objs2))
    out["rename_only"] = {
        "commit": c3,
        "by_type": by_type(objs3, new3),
        "new_objects": [{"sha": h, "type": objs3[h]} for h in new3],
        "helper_blob": rev(repo, home, "HEAD:src/helper.py"),
        "blob_same_as_util": rev(repo, home, "HEAD:src/helper.py") == after["blobs"]["src/util.py"],
    }

    # ---- depth: 文件在第 d 层目录下 ----------------------------------------------------------------
    depth_rows = []
    for d in range(1, 9):
        r = os.path.join(tmp, f"depth{d}")
        init_repo(r, home)
        rel = "/".join([f"d{i}" for i in range(d - 1)] + ["file.txt"])
        write_files(r, {rel: "v1\n"})
        commit_all(r, home, T0, "base")
        b = objects_of(r, E)
        write_files(r, {rel: "v2\n"})
        commit_all(r, home, T0 + 60, "edit")
        a = objects_of(r, E)
        depth_rows.append({"depth": d, "path": rel, **by_type(a, sorted(set(a) - set(b)))})
    out["depth"] = depth_rows

    # ---- same_content: 另一个仓库, 同样的内容 ------------------------------------------------------
    repo2 = os.path.join(tmp, "repo2")
    init_repo(repo2, home)
    write_files(repo2, {
        "doc/guide.md": FILES["docs/guide.md"],      # 目录名从 docs 换成 doc
        "src/main.py": FILES["src/main.py"],
        "src/util.py": FILES["src/util.py"],
        "README.md": FILES["README.md"],
    })
    d1 = commit_all(repo2, home, T0, "elsewhere")
    same = {
        "commit": d1,
        "blobs_equal": {p: rev(repo2, home, f"HEAD:{q}") == first["blobs"][p]
                        for p, q in [("README.md", "README.md"), ("src/main.py", "src/main.py"),
                                     ("src/util.py", "src/util.py"), ("docs/guide.md", "doc/guide.md")]},
        "src_tree": rev(repo2, home, "HEAD:src"),
        "src_tree_equal": rev(repo2, home, "HEAD:src") == first["src_tree"],
        "doc_tree": rev(repo2, home, "HEAD:doc"),
        "doc_tree_equal_to_docs_tree": rev(repo2, home, "HEAD:doc") == first["docs_tree"],
        "root_tree_equal": rev(repo2, home, "HEAD^{tree}") == first["root_tree"],
    }
    # 往 src 里多放一个文件, src 这张表就变了
    write_files(repo2, {"src/extra.py": "x = 1\n"})
    d2 = commit_all(repo2, home, T0 + 60, "one more file")
    same["src_tree_after_extra"] = rev(repo2, home, "HEAD:src")
    same["src_tree_changed"] = rev(repo2, home, "HEAD:src") != first["src_tree"]
    # 同一棵树, 提交两次
    git("commit", "-q", "--allow-empty", "-m", "same tree again", cwd=repo, env=env_with(T0 + 180, home))
    c4 = rev(repo, home, "HEAD")
    same["twice"] = {
        "commit_a": c3, "commit_b": c4,
        "tree_a": rev(repo, home, f"{c3}^{{tree}}"), "tree_b": rev(repo, home, f"{c4}^{{tree}}"),
        "tree_equal": rev(repo, home, f"{c3}^{{tree}}") == rev(repo, home, f"{c4}^{{tree}}"),
        "commit_text_b": git("cat-file", "commit", c4, cwd=repo, env=E).rstrip("\n"),
    }
    out["same_content"] = same

    # ---- hand_hash: 自己算 SHA-1 ------------------------------------------------------------------
    def hand(kind, sha):
        body = git("cat-file", kind, sha, cwd=repo, env=E, binary=True)
        return hashlib.sha1(b"%s %d\0" % (kind.encode(), len(body)) + body).hexdigest()

    hello = hashlib.sha1(b"blob 12\0hello world\n").hexdigest()
    out["hand_hash"] = {
        "commit": {"git": c4, "hashlib": hand("commit", c4)},
        "root_tree": {"git": rev(repo, home, "HEAD^{tree}"), "hashlib": hand("tree", rev(repo, home, "HEAD^{tree}"))},
        "blob_util": {"git": rev(repo, home, "HEAD:src/helper.py"),
                      "hashlib": hand("blob", rev(repo, home, "HEAD:src/helper.py"))},
        "hello_world": {"hashlib": hello,
                        "git": git("hash-object", "--stdin", cwd=repo, env=E, inp="hello world\n").strip()},
        "hello_header": "blob 12\\0hello world\\n",
    }
    out["hand_hash"]["all_equal"] = all(
        v["git"] == v["hashlib"] for k, v in out["hand_hash"].items() if isinstance(v, dict))

    # ---- hash_chain: 20 个提交, 改第 10 个的说明 -----------------------------------------------------
    repo3 = os.path.join(tmp, "repo3")
    init_repo(repo3, home)
    N = 20
    msgs, commits = [], []
    for i in range(N):
        write_files(repo3, {"log.txt": "".join(f"line {j}\n" for j in range(i + 1))})
        msgs.append(f"c{i + 1:02d}")
        commits.append(commit_all(repo3, home, T0 + i * 60, msgs[-1]))
    trees = [rev(repo3, home, f"{c}^{{tree}}") for c in commits]

    def plumbing(tree, parent, msg, ts):
        args = ["commit-tree", tree] + (["-p", parent] if parent else []) + ["-m", msg]
        return git(*args, cwd=repo3, env=env_with(ts, home)).strip()

    redo = [plumbing(trees[i], commits[i - 1] if i else None, msgs[i], T0 + i * 60) for i in range(N)]
    K = 9
    new = list(commits)
    new[K] = plumbing(trees[K], commits[K - 1], msgs[K] + ", 说明改了", T0 + K * 60)
    for i in range(K + 1, N):
        new[i] = plumbing(trees[i], new[i - 1], msgs[i], T0 + i * 60)
    changed = [i for i in range(N) if new[i] != commits[i]]
    E3 = env_with(home=home)
    bare = os.path.join(tmp, "origin.git")
    git("clone", "-q", "--bare", repo3, bare, env=E3)
    git("remote", "add", "origin", bare, cwd=repo3, env=E3)
    git("push", "-q", "origin", "main", cwd=repo3, env=E3)
    git("update-ref", "refs/heads/main", new[N - 1], cwd=repo3, env=E3)
    rej = subprocess.run(["git", "push", "origin", "main"], cwd=repo3, env=E3, capture_output=True, text=True)
    git("push", "-q", "--force", "origin", "main", cwd=repo3, env=E3)
    out["hash_chain"] = {
        "n": N, "rewritten_index": K, "rewritten_message": msgs[K] + ", 说明改了",
        "plumbing_reproduces": redo == commits,
        "n_changed": len(changed), "changed_from": changed[0] if changed else None,
        "old": commits, "new": new,
        "tip_tree_old": rev(repo3, home, f"{commits[N - 1]}^{{tree}}"),
        "tip_tree_new": rev(repo3, home, f"{new[N - 1]}^{{tree}}"),
        "push_rejected_returncode": rej.returncode,
        "push_rejected_stderr": rej.stderr.strip(),
        "force_push_head_on_origin": git("rev-parse", "refs/heads/main", cwd=bare, env=E3).strip() == new[N - 1],
    }

    # ---- branch_files: 分支是一个文件 ---------------------------------------------------------------
    def read(rel):
        with open(os.path.join(repo3, ".git", rel), "rb") as f:
            b = f.read()
        return {"content": b.decode(), "bytes": len(b)}

    out["branch_files"] = {"HEAD": read("HEAD"), "refs/heads/main": read("refs/heads/main"),
                           "short": git("rev-parse", "--short=7", "HEAD", cwd=repo3, env=E3).strip(),
                           "full": rev(repo3, home, "HEAD")}

    save(out_path, out)
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
