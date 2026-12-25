#!/usr/bin/env bash
# Compile Winding.lean against the isolated Lean install. Never builds Mathlib.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); base=${LEAN_SESSION_HOME:-$HOME/.cache/lean-session-theory}
export ELAN_HOME=$base/elan PATH=$base/elan/bin:$PATH
cd "$base/proj"; LEAN_PATH=$(lake env printenv LEAN_PATH); export LEAN_PATH
lean "$here/Winding.lean"
