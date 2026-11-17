"""Compare contact timing across the two halves of the recentered gait."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium

from analysis.weight_programming_sol61.orbit_contact_boundary_v1 import trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bridge", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bridge = json.loads(args.bridge.read_text())
    env = gymnasium.make("HalfCheetah-v4")
    try:
        rows = trace(env.unwrapped, bridge["realized"], 2)
    finally:
        env.close()
    args.output.write_text(json.dumps({"source": str(args.bridge), "trace": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
