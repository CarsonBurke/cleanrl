#!/usr/bin/env bash
# Compiles this folder with the shared Lean toolchain. Prints the axioms each main theorem uses.
# Usage: check.sh [File ...]   (default: all, in dependency order; needs ../budget compiled first)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); D=~/.cache/lean-session-theory
export ELAN_HOME=$D/elan PATH=$D/elan/bin:$PATH; out=$D/session_olean/floor; mkdir -p "$out"; cd "$D/proj"
[ -f "$D/session_olean/Budget.olean" ] || "$here/../budget/check.sh"
export LEAN_PATH=$(lake env printenv LEAN_PATH):$out:$D/session_olean
for f in ${@:-Forget Tight Relevant}; do echo "== $f"; lean -R "$here" -o "$out/$f.olean" "$here/$f.lean"; done
