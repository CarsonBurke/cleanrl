# Unfinished proofs

Copied from scratch folders on 26 Dec 2026, when the agents writing them ran out of usage. Not registered in any `check.sh`, not reviewed, not results.

- `own_unbroken/P1` to `P4`: parts of a planned `BamdpOwnUnbroken.lean`, the one equation act by act in one unbroken life. Moves known, finitely many acts, every place left at a bounded price (`Back`). `P1` to `P3` compile, with the bound `near` (`8 (log₂ N + 1)` times any agent's loss plus that price). `P4` doesn't: `paid_mean`, line 70, times out at `whnf`, also with 16 times the heartbeats. The planned counterexample with a trap isn't in these files.
- `stretch_read/A`, `B`: start of an independent read of `BamdpStretch`. `A` compiles. `B` doesn't: `loose_sub`, line 90, times out at `whnf`, also with 16 times the heartbeats, and `loose_lim` needs it.

Each part imports the one before it, so compile them in order with their folder's outputs on `LEAN_PATH` beside `bamdp_olean`.
