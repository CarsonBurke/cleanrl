# Energy AWR-PL v4 results

HalfCheetah-v4, 8M steps, seed 1, 64 bins. Control `sepclip_control_head_619441fc`:
2457 @1M, 4626 @2M, 8923 final.

| Arm | Job | @1M | @2M | Outcome | cond. entropy | conditional KL | alpha | coupling KL |
|---|---|---|---|---|---|---|---|---|
| chi2 (1+z)_+, K=2 | 20107 | 533 | 1249 | cancelled at ~3.9M (2110) | -0.81 | 0.037 | 1.99 | 2.31 |
| exp AWR, K=2 | 20108 | 706 | 1729 | cancelled at ~3.8M (2516) | -1.23 | 0.038 | 2.49 | 2.05 |
| chi2, K=8 | 20109 | 764 | 1683 | cancelled at ~3.0M (2095) | -1.44 | 0.038 | 1.96 | 5.26 |
| signed linear z, K=2 | 20111 | 1770 | 3613 | stalls at ~3.6k, then collapses: 122 final | -4.67 | 0.045 | 2.95 | 8.40 |

Reading:
- Non-negative weights (a real target distribution): the policy barely narrows and the
  learning is very slow. With one action per state, the reweighted target is mostly the
  policy fitting its own sampled noise. That noise spends the KL budget, which the dual
  keeps at ~2x the target, so the advantage signal hardly moves anything.
- Signed linear force: it learns faster, then grows its coupling (KL 8.4) and collapses,
  like v2's pl arm (coupling KL 35, -291). It does this with an exact conditional-KL trust
  region instead of a per-cell clip. So the failure is the per-cell PL direction itself
  (it is not ascent on the executed joint: Codex counterexample), not the clip. Measuring
  the KL per cell at stored contexts does not bound how the executed K-sweep law changes.
- Conclusion: fitting PL to single sampled actions is the wrong target in RL. v5 replaces
  it with exact per-cell target distributions from a pairwise advantage critic.
