#!/usr/bin/env bash
# Submit through mlq with XDG_RUNTIME_DIR explicitly set for autocull access.
set -euo pipefail
cd "$(dirname "$0")/.."

# Bash parses the complete function before executing, so an active invocation
# does not resume reading the middle of a subsequently edited launcher.
main() {
    mlq daemon status >/dev/null
    mkdir -p benchmarks/sepclip_weight_inputs_v1
    .venv/bin/python -u scripts/autocull.py \
        --ref sepclip_enn_dct_v1_control --only sepclip_weight_inputs_fixed_code_v2 \
        --enforce all --yes --watch 600 \
        >benchmarks/sepclip_weight_inputs_v1/fixed_code_v2_autocull.log 2>&1 &
    supervisor_pid=$!
    cleanup() {
        kill "$supervisor_pid" 2>/dev/null || true
        wait "$supervisor_pid" 2>/dev/null || true
    }
    trap cleanup EXIT

    .venv/bin/python -u cleanrl/weight_aware/ppo_continuous_action_sepclip_weight_inputs_fixed_code_v2.py \
        --exp-name sepclip_weight_inputs_fixed_code_v2 --env-id HalfCheetah-v4 \
        --num-envs 16 --env-threads 2 --total-timesteps 8000000 --seed 1 \
        --learning-rate 0.0024 --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 \
        --compile --compile-mode reduce-overhead --save-model

    .venv/bin/python scripts/score_runs.py sepclip_weight_inputs sepclip_enn_dct_v1_control \
        --env HalfCheetah-v4 --last 20 --at 1M,2M,4M,6M \
        >benchmarks/sepclip_weight_inputs_v1/fixed_code_v2_scores.txt
}
main "$@"
