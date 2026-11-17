#!/usr/bin/env bash
# Meta-training comparison: 3 meta-seeds x methods at a v9-like budget (3000 meta-steps ~ 1.6 h of v9).
cd "$(dirname "$0")/../.."
export TOY_THREADS=2
jobs=()
for seed in 0 1 2; do
  jobs+=("tbptt --K 1 --seed $seed" "tbptt --K 4 --seed $seed" "tbptt --K 16 --seed $seed"
         "tbptt --K 4 --keys all --seed $seed"
         "nres_frozen --seed $seed" "nres_frozen --lr 0.005 --seed $seed" "nres_online --seed $seed" "pes --seed $seed"
         "nres_online --keys all --seed $seed" "hybrid --K 4 --seed $seed")
done
printf '%s\n' "${jobs[@]}" | xargs -P 6 -I{} sh -c 'name=$(echo "{}" | tr -d "-" | tr " " "_"); .venv/bin/python benchmarks/mwdiag_credit/meta.py {} --steps 3000 --out benchmarks/mwdiag_credit/results/meta_$name.json > benchmarks/mwdiag_credit/results/meta_$name.log 2>&1'
