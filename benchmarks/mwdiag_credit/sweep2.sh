#!/usr/bin/env bash
# Second sweep: every ES variant at the stable lr 0.005, and the hybrid with a direction-only trunk.
cd "$(dirname "$0")/../.."
export TOY_THREADS=2
jobs=()
for seed in 0 1 2; do
  jobs+=("nres_online --lr 0.005 --seed $seed" "pes --lr 0.005 --seed $seed" "nres_frozen --lr 0.005 --keys all --seed $seed"
         "hybrid --K 4 --lr 0.005 --seed $seed" "hybrid --K 4 --lr 0.005 --seed $seed --dironly")
done
printf '%s\n' "${jobs[@]}" | xargs -P 6 -I{} sh -c 'args="{}"; env=""; case "$args" in *--dironly*) env="TRUNK_DIRECTION_ONLY=1"; args=$(echo "$args" | sed "s/ --dironly//");; esac; name=$(echo "{}" | tr -d "-" | tr " " "_"); env $env .venv/bin/python benchmarks/mwdiag_credit/meta.py $args --steps 3000 --out benchmarks/mwdiag_credit/results/meta_$name.json > benchmarks/mwdiag_credit/results/meta_$name.log 2>&1'
