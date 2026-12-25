#!/usr/bin/env bash
# Compile the files here, and the one bound reused from neon/robust, against the isolated Lean install.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); base=${LEAN_SESSION_HOME:-$HOME/.cache/lean-session-theory}
export ELAN_HOME=$base/elan PATH=$base/elan/bin:$PATH
out=$base/session_olean; mkdir -p "$out"; cd "$base/proj"
LEAN_PATH=$(lake env printenv LEAN_PATH):$out; export LEAN_PATH
lean -R "$here/../neon/robust" -o "$out/MisspecifiedLinear.olean" "$here/../neon/robust/MisspecifiedLinear.lean" >/dev/null & a=$!
lean -R "$here" -o "$out/OneLife.olean" "$here/OneLife.lean" & b=$!
wait $a; wait $b
lean "$here/Tolerance.lean" & a=$!
lean "$here/Promise.lean" & b=$!
wait $a; wait $b
