#!/usr/bin/env bash
# Submit this launcher through mlq; all children share its foreground process group.
set -euo pipefail
cd "$(dirname "$0")/.."

arm="${1:?expected attached, detached or control}"
case "$arm" in
    attached|detached)
        trainer=cleanrl/weight_aware/ppo_continuous_action_sepclip_weight_inputs_v1.py
        extra_args=(--weight-input-mode "$arm" --save-model)
        ;;
    control)
        trainer=cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py
        extra_args=()
        ;;
    *) echo "expected attached, detached or control" >&2; exit 2 ;;
esac

# The queue's clean environment must explicitly carry its runtime socket path.
# Fail before training if the supervisor cannot reach the machine-wide daemon.
mlq daemon status >/dev/null
mkdir -p benchmarks/sepclip_weight_inputs_v1
.venv/bin/python -u scripts/autocull.py \
    --ref sepclip_enn_dct_v1_control --only sepclip_weight_inputs_v1 \
    --protect sepclip_weight_inputs_v1_control --enforce all --yes --watch 600 \
    >"benchmarks/sepclip_weight_inputs_v1/${arm}_autocull.log" 2>&1 &
supervisor_pid=$!
cleanup() {
    kill "$supervisor_pid" 2>/dev/null || true
    wait "$supervisor_pid" 2>/dev/null || true
}
trap cleanup EXIT

.venv/bin/python -u "$trainer" --exp-name "sepclip_weight_inputs_v1_${arm}" \
    --env-id HalfCheetah-v4 --num-envs 16 --env-threads 2 \
    --total-timesteps 8000000 --seed 1 --learning-rate 0.0024 \
    --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 \
    --compile --compile-mode reduce-overhead "${extra_args[@]}"

.venv/bin/python scripts/score_runs.py sepclip_weight_inputs_v1 sepclip_enn_dct_v1_control \
    --env HalfCheetah-v4 --last 20 --at 1M,2M,4M,6M \
    >"benchmarks/sepclip_weight_inputs_v1/${arm}_scores.txt"
