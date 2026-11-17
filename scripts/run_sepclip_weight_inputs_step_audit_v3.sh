#!/usr/bin/env bash
# Submit through mlq with its runtime directory explicitly included.
set -euo pipefail
cd "$(dirname "$0")/.."

main() {
    local arm="${1:?expected attached or detached}"
    case "$arm" in
        attached|detached) ;;
        *) echo "expected attached or detached" >&2; exit 2 ;;
    esac
    mlq daemon status >/dev/null
    mkdir -p benchmarks/sepclip_weight_inputs_v1
    .venv/bin/python -u scripts/autocull.py \
        --ref sepclip_enn_dct_v1_control --only sepclip_weight_inputs_step_audit_v3 \
        --enforce all --yes --watch 600 \
        >"benchmarks/sepclip_weight_inputs_v1/step_audit_v3_${arm}_autocull.log" 2>&1 &
    supervisor_pid=$!
    cleanup() {
        kill "$supervisor_pid" 2>/dev/null || true
        wait "$supervisor_pid" 2>/dev/null || true
    }
    trap cleanup EXIT

    .venv/bin/python -u cleanrl/weight_aware/ppo_continuous_action_sepclip_weight_inputs_step_audit_v3.py \
        --weight-input-mode "$arm" --exp-name "sepclip_weight_inputs_step_audit_v3_${arm}" \
        --env-id HalfCheetah-v4 --num-envs 16 --env-threads 2 \
        --total-timesteps 8000000 --seed 1 --learning-rate 0.0024 \
        --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 \
        --compile --compile-mode reduce-overhead --save-model
}
main "$@"
