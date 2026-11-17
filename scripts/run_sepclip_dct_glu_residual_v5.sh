#!/usr/bin/env bash
# Submit through mlq; both arms use the same trainer and host execution path.
set -euo pipefail
cd "$(dirname "$0")/.."

arm="${1:?expected frozen or adaptive}"
case "$arm" in
    frozen) activation_args=(--no-learn-dct) ;;
    adaptive) activation_args=(--learn-dct) ;;
    *) echo "expected frozen or adaptive" >&2; exit 2 ;;
esac
prefix=sepclip_dct_glu_residual_v5
mkdir -p "benchmarks/$prefix"
mlq daemon status >"benchmarks/$prefix/${arm}_daemon_status.txt"
.venv/bin/python -u scripts/autocull.py \
    --ref sepclip_enn_dct_v1_control --only "$prefix" \
    --protect "${prefix}_frozen" --enforce all --yes --watch 600 \
    >"benchmarks/$prefix/${arm}_autocull.log" 2>&1 &
supervisor_pid=$!
cleanup() {
    kill "$supervisor_pid" 2>/dev/null || true
    wait "$supervisor_pid" 2>/dev/null || true
}
trap cleanup EXIT

.venv/bin/python -u cleanrl/ppo_continuous_action_sepclip_dct_glu_residual_v5.py \
    --env-id HalfCheetah-v4 --num-envs 16 --env-threads 2 \
    --exp-name "${prefix}_${arm}" --total-timesteps 8000000 --seed 1 \
    --learning-rate 0.0024 --actor-lr-scale 1.0 --no-norm-adv --no-clip-vloss \
    --clip-coef-upper 0.2 --compile --compile-mode reduce-overhead --save-model \
    "${activation_args[@]}"

.venv/bin/python scripts/score_runs.py "$prefix" sepclip_enn_dct_v1_control sepclip_enn_actor_quarter_v4 \
    --env HalfCheetah-v4 --last 20 --at 1M,2M,4M,6M \
    >"benchmarks/$prefix/${arm}_scores.txt"
