#!/usr/bin/env bash
# Build kernel_attribution.c with host_graph's flags into a temp dir and run it for 8 and 64 envs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
cc -O3 -march=native -std=c11 -ffp-contract=off -o "$build/attr" "$here/kernel_attribution.c" -lm
for n in 8 64; do "$build/attr" "$n"; done
