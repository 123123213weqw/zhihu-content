#!/bin/bash
# 把 git 快照一篇的全部实测重跑一遍。在服务器本机跑,用法: bash run_all.sh <git 仓库的路径> [工作目录]
#
# 真实仓库用 git 自己的仓库(github.com/git/git),检出到 v2.56.1。
# 约定:四个脚本一个跑完再跑下一个,都绑在同一个核上(默认是 2 号核,PIN 可以改);每个脚本之前先把核跑热 8 秒,
# 因为有的机器空闲时降频。耗时只在跑的那台机器上成立,机器和 git 版本记在每个结果文件的 env 里。
set -e
cd "$(dirname "$0")"
REPO=${1:?用法: bash run_all.sh <git 仓库的路径> [工作目录]}
WORK=${2:-$(mktemp -d /tmp/git-bench-XXXXXX)}
mkdir -p results
PIN=${PIN:-"taskset -c 2"}

warm() { $PIN python3 warm.py; }

warm; $PIN python3 bench_tiny.py   results/tiny.json
warm; $PIN python3 bench_naive.py  "$REPO" results/naive.json "$WORK/naive"
warm; $PIN python3 bench_real.py   "$REPO" results/real.json 1200
warm; $PIN python3 bench_status.py "$REPO" results/status.json
echo "都跑完了,结果在 results/。下一步: python3 calc.py,再 python3 gen_figs.py"
