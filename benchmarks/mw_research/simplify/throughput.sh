#!/usr/bin/env bash
# Back-to-back 40-iteration runs (4 agents x 16 envs x 1024 steps) under the same machine load:
# v13 (fresh rule, one 8M lifetime per slot: no reset inside the window), mw_min_v1 compiled, mw_min_v1 eager.
set -e
COMMON="--env-id HalfCheetah-v4 --num-agents 4 --num-envs 16 --seed 1 --env-threads 4 --compile-mode reduce-overhead"
.venv/bin/python -u cleanrl/meta_writer/ppo_continuous_action_meta_writer_v13.py $COMMON --exp-name mw_min_tp_v13 \
  --total-timesteps 655360 --lifetime-steps 8000000 --noise power_spherical --compile > /dev/null
.venv/bin/python -u cleanrl/meta_writer/ppo_continuous_action_mw_min_v1.py $COMMON --exp-name mw_min_tp_v1 \
  --total-timesteps 671360 --compile > /dev/null
.venv/bin/python -u cleanrl/meta_writer/ppo_continuous_action_mw_min_v1.py $COMMON --exp-name mw_min_tp_v1_eager \
  --total-timesteps 671360 --no-compile > /dev/null
