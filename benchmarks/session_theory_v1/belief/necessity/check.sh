#!/usr/bin/env bash
# Compile this folder against the isolated Lean install. Never builds Mathlib.
# First run only: lake exe cache get Mathlib.Probability.Distributions.Gaussian.Multivariate \
#   Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence Mathlib.LinearAlgebra.Matrix.HadamardMatrix Mathlib.Analysis.Real.Pi.Bounds \
#   Mathlib.MeasureTheory.Integral.Pi Mathlib.Tactic
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); base=${LEAN_SESSION_HOME:-$HOME/.cache/lean-session-theory}
export ELAN_HOME=$base/elan PATH=$base/elan/bin:$PATH
out=$base/session_olean/necessity; mkdir -p "$out"; cd "$base/proj"
LEAN_PATH=$(lake env printenv LEAN_PATH):$out; export LEAN_PATH
for f in ${@:-Life Needle Instances Coverage Probe Forget Gates}; do echo "== $f"; lean -R "$here" -o "$out/$f.olean" "$here/$f.lean"; done
