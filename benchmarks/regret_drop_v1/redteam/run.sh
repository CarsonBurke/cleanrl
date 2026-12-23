#!/bin/sh
# run.sh <tag> <script> args...   submits one job
tag=$1; shift
exec mlq submit -q --name rt_$tag --max-parallel-runs 10 --vram 0 --cpus 1 --cwd /home/marvin/Documents/repositories/cleanrl --env OMP_NUM_THREADS=1 -- .venv/bin/python -u benchmarks/regret_drop_v1/redteam/"$@"
