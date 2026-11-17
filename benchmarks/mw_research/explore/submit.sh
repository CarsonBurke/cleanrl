#!/usr/bin/env bash
# submit.sh <run name> <version stem> <checkpoint arm> [extra args...]: one 8M HalfCheetah deployment, protocol flags.
# MAXPAR=3 for jobs over ~5 GB (PROTOCOL GPU memory).
set -euo pipefail
name=$1 stem=$2 arm=$3; shift 3
mlq submit --name "$name" --priority 10 --max-parallel-runs "${MAXPAR:-4}" --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env CLEANRL_ENV_SPIN=5000 -- \
  .venv/bin/python -u "cleanrl/meta_writer/ppo_continuous_action_${stem}.py" \
  --env-id HalfCheetah-v4 --num-agents 4 --num-envs 16 --exp-name "$name" --total-timesteps 8000000 --seed 1 \
  --env-threads 4 --compile --compile-mode reduce-overhead \
  --rule-checkpoint "benchmarks/mw_research/explore/checkpoints/${stem}_${arm}.pt" \
  --meta-learning-rate 5e-5 --write-kl 0.01 "$@"
