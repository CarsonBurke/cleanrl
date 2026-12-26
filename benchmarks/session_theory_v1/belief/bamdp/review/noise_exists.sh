#!/usr/bin/env bash
# Compile NoiseExists.lean. It needs Mathlib modules that the shared install does not have built. They are built once into an overlay of links, the install itself is not touched.
# Run ../check.sh first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); base=${LEAN_SESSION_HOME:-$HOME/.cache/lean-session-theory}
export ELAN_HOME=$base/elan PATH=$base/elan/bin:$PATH
cd "$base/proj"; ml=$base/proj/.lake/packages/mathlib; over=$base/ml_overlay
[ -d "$over" ] || { mkdir -p "$over.part"; cp -rs "$ml/.lake/build/lib/lean/." "$over.part/"; mv "$over.part" "$over"; }
LEAN_PATH=$over:$(lake env printenv LEAN_PATH):$base/bamdp_olean; export LEAN_PATH
build() { # a module after the modules it imports
  local f=${1//.//} d
  [ -e "$over/$f.olean" ] && return 0
  for d in $(sed -nE 's/^(public )?(meta )?import (all )?(Mathlib[A-Za-z0-9_.]*).*/\4/p' "$ml/$f.lean"); do build "$d"; done
  mkdir -p "$over/$(dirname "$f")"
  lean -Dpp.unicode.fun=true -DmaxSynthPendingDepth=3 -DautoImplicit=false -o "$over/$f.olean" -i "$over/$f.ilean" "$ml/$f.lean" > /dev/null
}
build Mathlib.Probability.Independence.InfinitePi
for f in NoiseExists CoinWorld; do lean "$here/$f.lean"; done
