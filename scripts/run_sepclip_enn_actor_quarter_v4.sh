#!/usr/bin/env bash
# Submit through mlq with --inherit-env XDG_RUNTIME_DIR for the supervisor socket.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p benchmarks/sepclip_enn_actor_quarter_v4
# Fail before training if the job cannot contact the daemon needed for supervision.
mlq daemon status >benchmarks/sepclip_enn_actor_quarter_v4/daemon_status.txt
.venv/bin/python -u scripts/autocull.py \
    --ref sepclip_enn_dct_v1_control --only sepclip_enn_actor_quarter_v4 \
    --enforce all --yes --watch 600 \
    >benchmarks/sepclip_enn_actor_quarter_v4/autocull.log 2>&1 &
supervisor_pid=$!
cleanup() {
    kill "$supervisor_pid" 2>/dev/null || true
    wait "$supervisor_pid" 2>/dev/null || true
}
trap cleanup EXIT

.venv/bin/python -u cleanrl/ppo_continuous_action_sepclip_enn_actor_quarter_v4.py \
    --env-id HalfCheetah-v4 --num-envs 16 --env-threads 2 \
    --exp-name sepclip_enn_actor_quarter_v4 --total-timesteps 8000000 --seed 1 \
    --learning-rate 0.0024 --actor-lr-scale 0.25 --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 \
    --compile --compile-mode reduce-overhead --save-model

.venv/bin/python scripts/score_runs.py sepclip_enn_dct_v1 sepclip_enn_free_bandwidth_v2 sepclip_enn_author_init_v3 sepclip_enn_actor_quarter_v4 \
    --env HalfCheetah-v4 --last 20 --at 1M,2M,4M,6M \
    >benchmarks/sepclip_enn_actor_quarter_v4/scores.txt
