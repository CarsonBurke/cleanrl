#!/usr/bin/env bash
# Queue this launcher with mlq; keep the trainer and supervisor in its process group.
set -euo pipefail
cd "$(dirname "$0")/.."

arm="${1:?expected control or enn}"
case "$arm" in
    control) trainer=cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py ;;
    enn) trainer=cleanrl/ppo_continuous_action_sepclip_enn_dct_v1.py ;;
    *) echo "expected control or enn" >&2; exit 2 ;;
esac

mkdir -p benchmarks/sepclip_enn_dct_v1
.venv/bin/python -u scripts/autocull.py \
    --ref sepclip_control_head_619441fc --only sepclip_enn_dct_v1 \
    --protect sepclip_enn_dct_v1_control --enforce all --yes --watch 600 \
    >"benchmarks/sepclip_enn_dct_v1/${arm}_autocull.log" 2>&1 &
supervisor_pid=$!
cleanup() {
    kill "$supervisor_pid" 2>/dev/null || true
    wait "$supervisor_pid" 2>/dev/null || true
}
trap cleanup EXIT

extra_args=()
if [[ "$arm" == enn ]]; then extra_args+=(--save-model); fi
.venv/bin/python -u "$trainer" \
    --env-id HalfCheetah-v4 --num-envs 16 --env-threads 2 \
    --exp-name "sepclip_enn_dct_v1_${arm}" --total-timesteps 8000000 --seed 1 \
    --learning-rate 0.0024 --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 \
    --compile --compile-mode reduce-overhead "${extra_args[@]}"

.venv/bin/python scripts/score_runs.py sepclip_enn_dct_v1 \
    --env HalfCheetah-v4 --last 20 --at 1M,2M,4M,6M \
    >"benchmarks/sepclip_enn_dct_v1/${arm}_scores.txt"
