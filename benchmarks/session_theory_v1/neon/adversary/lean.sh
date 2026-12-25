#!/bin/bash
# usage: lean.sh File.lean  (checks a file against the shared Mathlib project)
export ELAN_HOME=/home/marvin/.cache/lean-session-theory/elan PATH=/home/marvin/.cache/lean-session-theory/elan/bin:$PATH
f=$(realpath "$1"); cd /home/marvin/.cache/lean-session-theory/proj && timeout 120 lake env lean "$f"
