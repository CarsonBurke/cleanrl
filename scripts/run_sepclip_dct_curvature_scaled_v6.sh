#!/usr/bin/env bash
# Queue with mlq and inherit XDG_RUNTIME_DIR for the scoped supervisor.
set -euo pipefail
cd "$(dirname "$0")/.."

prefix=sepclip_dct_curvature_scaled_v6
mkdir -p "benchmarks/$prefix"
mlq daemon status >"benchmarks/$prefix/daemon_status.txt"
.venv/bin/python -u scripts/autocull.py \
    --ref sepclip_enn_dct_v1_control --only "$prefix" \
    --enforce all --yes --watch 600 \
    >"benchmarks/$prefix/autocull.log" 2>&1 &
supervisor_pid=$!
cleanup() {
    kill "$supervisor_pid" 2>/dev/null || true
    wait "$supervisor_pid" 2>/dev/null || true
}
trap cleanup EXIT

.venv/bin/python -u cleanrl/ppo_continuous_action_sepclip_dct_curvature_scaled_v6.py \
    --env-id HalfCheetah-v4 --num-envs 16 --env-threads 2 \
    --exp-name "$prefix" --total-timesteps 8000000 --seed 1 \
    --learning-rate 0.0024 --actor-lr-scale 1.0 --learn-dct \
    --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 \
    --compile --compile-mode reduce-overhead --save-model

.venv/bin/python scripts/score_runs.py "$prefix" sepclip_dct_glu_residual_v5 sepclip_enn_dct_v1_control \
    --env HalfCheetah-v4 --last 20 --at 1M,2M,4M,6M \
    >"benchmarks/$prefix/scores.txt"
