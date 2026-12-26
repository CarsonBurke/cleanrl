"""The test named at the end of the fifth test in RESULTS.md; NOT RUN, dropped. Further updates on the frozen data of another relived life, in which the body never got from its back to its feet.

usage (repo root): python benchmarks/practice_updates/second.py     saves second_1_{0 ... 100}.pt; then measure.py and starts.py on them
"""

import sys

import torch

sys.path[:0] = [".", "benchmarks/practice_updates"]
from event import SECOND  # noqa: E402
from learn import Probe, further, life  # noqa: E402


def main():
    fork = torch.load(SECOND, map_location="cpu", weights_only=False)
    g = life.agent()
    further(g, fork, "second", 1, 100, Probe(g, fork["storage"].numpy()))


if __name__ == "__main__":
    main()
