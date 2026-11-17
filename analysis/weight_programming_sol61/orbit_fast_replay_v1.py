"""Check the combined source, state-machine, and projector fast path."""
from analysis.weight_programming_sol61.orbit_landing_commit_v1 import main
from analysis.weight_programming_sol61.orbit_landing_projector_v1 import load_fast


if __name__ == "__main__":
    main(load_fast, label="fast_replay")
