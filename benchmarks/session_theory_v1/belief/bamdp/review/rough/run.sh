#!/usr/bin/env bash
# Compile the Lean files here against the oleans that ../../check.sh wrote. Writes nothing there.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); base=${LEAN_SESSION_HOME:-$HOME/.cache/lean-session-theory}
export ELAN_HOME=$base/elan PATH=$base/elan/bin:$PATH
cd "$base/proj"; LEAN_PATH=$(lake env printenv LEAN_PATH):$base/bamdp_olean; export LEAN_PATH
[ $# -gt 0 ] || set -- Sharper Shelter Instance
for f; do lean "$here/$f.lean"; done
