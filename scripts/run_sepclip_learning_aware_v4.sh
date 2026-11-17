#!/usr/bin/env bash
# Queue with mlq, explicit XDG_RUNTIME_DIR, and a declared concurrency limit.
set -euo pipefail
cd "$(dirname "$0")/.."

main() {
    local arm="${1:?expected meta, frozen or initial_context}"
    local extra_args=()
    case "$arm" in
        meta) extra_args=(--meta-enabled --weight-context current) ;;
        frozen) extra_args=(--no-meta-enabled --weight-context current) ;;
        initial_context) extra_args=(--meta-enabled --weight-context initial) ;;
        *) echo "expected meta, frozen or initial_context" >&2; exit 2 ;;
    esac
    mlq daemon status >/dev/null
    mkdir -p benchmarks/sepclip_learning_aware_v4
    .venv/bin/python -u scripts/autocull.py \
        --ref sepclip_enn_dct_v1_control --only sepclip_learning_aware_v4 \
        --enforce all --yes --watch 600 \
        >"benchmarks/sepclip_learning_aware_v4/${arm}_autocull.log" 2>&1 &
    supervisor_pid=$!
    cleanup() {
        kill "$supervisor_pid" 2>/dev/null || true
        wait "$supervisor_pid" 2>/dev/null || true
    }
    trap cleanup EXIT

    .venv/bin/python -u cleanrl/weight_aware/ppo_continuous_action_sepclip_learning_aware_exploration_v4.py \
        --exp-name "sepclip_learning_aware_v4_${arm}" \
        --env-id HalfCheetah-v4 --num-envs 16 --env-threads 2 \
        --total-timesteps 8000000 --seed 1 --learning-rate 0.0024 \
        --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 \
        --compile --compile-mode reduce-overhead --save-model "${extra_args[@]}"

    .venv/bin/python scripts/score_runs.py sepclip_learning_aware_v4 sepclip_enn_dct_v1_control \
        --env HalfCheetah-v4 --last 20 --at 1M,2M,4M,6M \
        >"benchmarks/sepclip_learning_aware_v4/${arm}_scores.txt"
}
main "$@"
