#!/usr/bin/env bash
# Compiles this folder with the shared Lean toolchain. Prints the axioms each main theorem uses.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); D=~/.cache/lean-session-theory
export ELAN_HOME=$D/elan PATH=$D/elan/bin:$PATH; mkdir -p "$D/session_olean"; cd "$D/proj"
export LEAN_PATH=$(lake env printenv LEAN_PATH):$D/session_olean
for f in Budget; do lean -R "$here" -o "$D/session_olean/$f.olean" "$here/$f.lean"; done
