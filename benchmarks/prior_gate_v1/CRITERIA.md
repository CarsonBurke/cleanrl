# Prior gate v1: criteria, written before any hypothesis was fitted

**Question.** From experience before an improvement only, do 32 random-prior hypotheses (a) consider the later, better
policy possible, and (b) rank it above equally unfamiliar policies that turned out bad?

**Data.** Eight seed-1 `prior_gate_log_v1` runs (SepClip base plus one changed setting each), full raw stream, a checkpoint
every ~131k steps. Policies are deterministic (Beta mean, lane-averaged normalizer frozen with the checkpoint).
Truth: mean discounted (0.99) return from ordinary episode starts, full 1,000-step episodes. No state restores.

**Cuts.** Per run: nearest checkpoint to 1M and 2.5M steps, and the checkpoint just before the largest 1M-step rise in true
return after 0.5M steps (dropped if within 300k of another cut). The incumbent is the checkpoint at the cut.

**Labels.** Margin m = max(5% of |incumbent|, 2 combined standard errors). Better: discounted return > incumbent + m and
undiscounted return also higher. Bad: discounted return < incumbent - m and undiscounted also lower. Else excluded.

**Candidates.** Better: up to 8 own-run later checkpoints, evenly spaced, and up to 4 other-run checkpoints. Bad, matched 1:1
without replacement: other-run checkpoints, one-joint lesions or sign flips, leg swaps between policies, action blends.
At most a third of a cut's bad set from one type where the pool allows. Matching: log nearest-neighbour distance of the
candidate's own episodes to prefix (s,a) data, and log RMS action divergence from the incumbent on prefix states;
caliper 0.35 in each log unit; unmatched better policies are dropped. Done with truths and distances only.

**Fit.** Prefix only, normalizer included. Per candidate: TD(0) mean q, and 32 reward-free deviations D_w = p_w + f_w with
p_w frozen random networks shared by every candidate of a cut. No-prior arm: identical with p_w = 0.
Hypothesis value: G[u,w] = mean over prefix episode starts of q + beta * D_w.
beta: maximum Gaussian log score of forecasts made at an earlier sub-cut (60% of the cut) for the run's own checkpoints
between sub-cut and cut. Fitted separately for each arm.

**Pass requires all of:**
1. Support: realized discounted return of the better policy inside [min_w, max_w] G for at least 80% of better candidates.
   (Reported with range width and with the same figure for bad candidates, since a huge range passes trivially.)
2. Ranking: score = Gaussian P(G[u] > G[incumbent]) from the 32 paired differences. AUC better vs matched bad, computed
   within cut and pooled, at least 0.7 with a 95% interval excluding 0.5, bootstrapping runs, then cuts, then policies.
3. It beats mean q alone, distance alone (negated), and the no-prior ensemble: paired bootstrap AUC difference > 0 with
   an interval excluding 0 for each.

**Inconclusive** if fewer than 5 runs or 40 matched pairs survive, or if over 25% of fits diverge
(|q| beyond twice the largest value the observed rewards allow, r_max/(1-0.99)).
Otherwise anything short of a pass is a **fail**.

Secondary, not deciding: own-run and other-run strata separately; results by distance tercile; upside calibration.
