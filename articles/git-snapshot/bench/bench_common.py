"""实测脚本共用的几样东西: 写死的提交身份和时间, 计时, 存 JSON。

身份和时间写死, 是为了结果能复现: 文件、树、提交的哈希每次跑都一样, 只有计时不一样。
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import time

T0 = 1767225600  # 2026-01-01 08:00:00 +0800, 演示用的起点, 单位秒

IDENT = {
    "GIT_AUTHOR_NAME": "Bench",
    "GIT_AUTHOR_EMAIL": "bench@example.com",
    "GIT_COMMITTER_NAME": "Bench",
    "GIT_COMMITTER_EMAIL": "bench@example.com",
    "GIT_CONFIG_NOSYSTEM": "1",      # 不读系统级的 git 配置
    "GIT_CONFIG_GLOBAL": os.devnull,  # 不读用户级的 git 配置
    "GIT_TERMINAL_PROMPT": "0",
    "LC_ALL": "C",
}


def env_with(ts=None, home=None):
    """清掉继承来的 GIT_* 变量, 换成写死的身份; ts 给了就把作者和提交时间都定成它。"""
    e = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    e.update(IDENT)
    if home:
        e["HOME"] = home
    if ts is not None:
        d = f"{ts} +0000"
        e["GIT_AUTHOR_DATE"] = d
        e["GIT_COMMITTER_DATE"] = d
    return e


def git(*args, cwd=None, env=None, inp=None, binary=False, check=True, timeout=900):
    if isinstance(inp, str):
        inp = inp.encode()
    r = subprocess.run(["git", *args], cwd=cwd, env=env, input=inp,
                       capture_output=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed ({r.returncode}): "
                           f"{r.stderr.decode(errors='replace')[:300]}")
    if binary:
        return r.stdout
    return r.stdout.decode(errors="replace")


def timed(fn, repeat=1):
    """跑 repeat 遍, 返回 (最后一遍的结果, 各遍的秒数)。"""
    out, ts = None, []
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t)
    return out, ts


def med(ts):
    return statistics.median(ts)


def save(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    print(f"wrote {path}")


def objects_of(cwd, env):
    """仓库里全部对象: {哈希: 类型}。"""
    out = git("cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)", cwd=cwd, env=env)
    d = {}
    for line in out.splitlines():
        h, t = line.split()
        d[h] = t
    return d


def env_info():
    info = {"git": git("--version").strip(), "date": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        info["cpu"] = out.stdout.strip()
    try:
        info["kernel"] = subprocess.run(["uname", "-r"], capture_output=True, text=True).stdout.strip()
        if os.path.exists("/sys/fs/cgroup/cpu.max"):
            with open("/sys/fs/cgroup/cpu.max") as f:
                info["cgroup_cpu_max"] = f.read().strip()
    except OSError:
        pass
    return info

class Batch:
    """一个常驻的 git cat-file --batch 进程: 写一行请求, 读一个对象。"""

    def __init__(self, repo, env=None):
        self.p = subprocess.Popen(["git", "cat-file", "--batch"], cwd=repo, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def read(self, req):
        """req 可以是 "<提交>:<路径>", 也可以是一个哈希。返回 (哈希, 内容, 秒数)。"""
        t = time.perf_counter()
        self.p.stdin.write(req.encode() + b"\n")
        self.p.stdin.flush()
        head = self.p.stdout.readline().split()
        body = self.p.stdout.read(int(head[2]))
        self.p.stdout.read(1)
        return head[0].decode(), body, time.perf_counter() - t   # 回应的第一行是: 哈希 类型 字节数

    def close(self):
        self.p.stdin.close()
        self.p.wait()
