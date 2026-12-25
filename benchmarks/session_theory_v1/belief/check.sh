#!/usr/bin/env bash
# Compile this folder against the isolated Lean install. Never builds Mathlib.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); base=${LEAN_SESSION_HOME:-$HOME/.cache/lean-session-theory}
export ELAN_HOME=$base/elan PATH=$base/elan/bin:$PATH
out=$base/session_olean; mkdir -p "$out"; cd "$base/proj"
LEAN_PATH=$(lake env printenv LEAN_PATH):$out; export LEAN_PATH
lean -R "$here" -o "$out/Kda.olean" "$here/Kda.lean"
lean -R "$here" -o "$out/Gauss.olean" "$here/Gauss.lean"
