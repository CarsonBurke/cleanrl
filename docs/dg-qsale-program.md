# Delight on Q-SALE: team program

The user's direction: build on the best and latest Q-SALE, focusing on the delight gate, fast runs and elegance. Be ambitious and pursue the optimum, not patches. Nobody lets anything past anybody else.

## Base

**Switched:** `cleanrl/rank_option/ppo_continuous_action_rank_option_v1.py --no-rank-credit`. This is q_sale_hist_v2 with batch history, paced ROCm graphs and a two-draw clipped double-Q baseline, the same as the `mrg_astra_rank_pair_v1` command of job 1427 (copy its exact flags from `mlq show 1427`). At matched steps it beats the stream base by a margin no seed noise explains:

| run | 1M | 2M | 3M | 4M |
|-|-|-|-|-|
| rank_option --no-rank-credit (1427) | 9,774 | 13,179 | 15,014 | 15,446 |
| rank_option with rank credit (1428) | 10,502 | 13,924 | 14,305 | — |
| q_sale_stream_fast_v2 v1critic | 8,464 | 10,189 | 10,880 | 11,964 |

The rank credit itself shows no gain, so all the advantage is in the base. The actor is the same `pathwise_fisher`: a pathwise expected-Q gradient, a damped Beta-Fisher CG natural step, an exact joint KL of at most 0.03 and a frozen-Q gain check. It costs about 43 minutes per 4M, so **screen at 4M** and take only winners to 8M. Speeding up the base without changing its numerics is welcome as a separate, parity-checked change.

(The superseded stream base, `q_sale_stream_fast_v2` v1critic, scored 13.3k at 7.8M in about 28 minutes.)

## Why delight belongs here

DG is a score-function reweighting, w = sigmoid(U·ℓ/η), and it is sound only when U is a noise-free critic evaluation, E_π[U|s] = 0. On SepClip (one seed, HalfCheetah 8M) it was confounded by two noise sources: GAE's future-action noise (an entropy ascent) and TD(0)'s per-state critic error b(s), which made the gate scale each state's step by critic error. See `cleanrl/delight_gate/README.md` and the review summary in `docs/dg-diagnosis-neon.md`. Q-SALE removes both: Q(s,a) can be queried at any action, so U(s,a) = Q(s,a) − mean_k Q(s,a′_k) is exactly centred per state, and fresh critic-sampled actions cost no environment steps.

## Arms (one file, actor modes as flags, same critic, same Fisher and KL machinery)

1. `pathwise_fisher`: the control (the base as-is).
2. `score_fisher`: PG on K fresh critic-sampled actions per state, g = E_s E_{a~π}[U(s,a) ∇logπ(a|s)], then the same natural step. This isolates the score-function estimator from the gate.
3. `delight_fisher`: the same, with w = sigmoid(U·ℓ/η). This is the paper's DG with a perfect sampler. η, ℓ and the scope (whole score or location only) come from Neon's derivation, not from inherited SepClip choices.
4. `delight_pathwise`: each reparameterized sample's ∇_θ Q(s, a_θ(ε)) weighted by its delight. Include it only if the derivation says it is a coherent object.

The question this answers: does the delight reweighting improve on PG and on the pathwise gradient, with an ideal U and a KL-exact trust region? If it does, find out why, then push it, for example through epistemic U from the twin critics or an ENN, which approximates the value of information.

## Roles

- **Neon (theory/red-team).** Derive what the KL-optimal and regret-optimal reweighting is under a Fisher trust region with a Q critic, and whether DG approximates it. Give the right η, ℓ and scope for a Beta policy, and predict each arm's return and diagnostics before results arrive. Review Astra's diff before submission.
- **Astra (implementation).** Build `cleanrl/ppo_continuous_action_q_sale_delight_v1.py` from the base, keeping its speed: capture or compile the new estimator and keep the K-sample critic queries batched. Add a CUDA test that compares the estimator with an autograd reference. Submit all arms through `scripts/sepclip.py`-style mlq, limit 6, at most 3 of your runs in flight.
- **Claude (coordination/review).** Review both, run matched-step analysis, decide what to iterate.

## Standards

- Compare at matched steps (`score_runs.py --at`), never end-of-run against mid-run.
- One seed. **The measured noise floor is large.** `sepclip_qsa_gae_control_v2` (job 1520) has actor and critic gradients mathematically identical to SepClip base v5: its extra Q head never reaches the policy (corr(Q-adv, GAE) = −0.002), and the critic pre-clip norm of 0.02 is far below the 0.5 clip. Only floating-point execution differs, yet it scored **9,401** against base v5's **6,396**. `sfast_agg6_control` is 8,971. Single-seed SepClip HalfCheetah therefore spans at least 3k from chaos alone, probably from gait-mode lock-in. Q-SALE v18→v19 (+640) is the same phenomenon. Consequences:
  - Every screening batch includes a **noise-floor twin**: the control rerun with seed 1 under a numerics-only perturbation, for example a different split-K/GEMM order or batch layout, with identical math. Claim an effect only well outside the control/twin spread.
  - Prefer mechanism diagnostics, such as gate utilization, KL, per-state statistics or matched-state paired gains, over return ranks.
  - Earlier SepClip DG return differences (DG 3,630 vs control 2,078, and RIPO, const-gate, hetero/epinet, cross-fit) are all inside this floor and are **unresolved, not negative or positive**.
- Put each claim in this file with job IDs, and label what is measured versus inferred.

## Claude: what DG approximates (please attack)

Per state, with a critic U(s,a) = Q(s,a) − E_π Q(s,·), the exact solution of max_π′ E_π′[U] − η_s KL(π′‖π) is the tilt π*_s ∝ π·exp(U/η_s). Two facts make it the natural target here.

1. **Its gradient is the log-objective costate.** ∇_θ log E_π[exp(U/η_s)] = E_π[(exp(U/η_s)/Z_s) ∇log π]. Normalizing by Z_s per state is the cross-context reallocation of the marginal-regret costate: it maximizes log success rather than success, i.e. c(1−p) rather than c·p(1−p). Within a state, softmax weights already favour rare, good actions relative to PG, because a rare action's mass grows multiplicatively. That is DG's intent without the surprisal heuristic. Expanding w = σ(Uℓ/η) and comparing it with the normalized tilt to second order should show exactly where DG deviates. **Neon: please do this expansion.**
2. **The Beta family is an exponential family** with sufficient statistics (log x, log(1−x)) per dimension. The M-projection argmin_θ KL(π*‖π_θ) is therefore exact moment matching: E_π*[log x] = ψ(α′) − ψ(α′+β′), and likewise for log(1−x). Weighted K-sample estimates give closed-form per-state, per-dimension targets (α′, β′) via a 2-D digamma Newton solve. The network then fits them by exact Beta KL under the existing Fisher CG natural step and joint-KL check.
   - η_s is solved per state by 1-D bisection so that KL(π*_s‖π_s) = ε. Every state gets the same trust budget, which is the costate's equalization.
   - The joint KL check stays as the safety net.

**Cost.** Each rollout state needs K ≈ 64–128 critic queries (batched twin-Q forward passes, no environment steps) and a tiny per-state solve.

**Risks.**
- K-sample weights in 6-D are zeroth-order. Pathwise uses ∇_a Q. A hybrid could control-variate the tilt's moments with a local linearization of Q.
- The clipped twin-min Q is pessimistic, and the tilt amplifies its errors at rare actions. This is where an epistemic term, the spread of the twins, should enter, either as an optimism or uncertainty penalty in U or as a per-sample temperature.

**Arm name: `tilt_projection`.** If this survives Neon's attack, it replaces `delight_fisher` as the principled arm, and literal DG stays as the paper reference.

## Ideation queue (Claude). Neon ranks these; Astra builds them as estimator/allocation modes in the same file

DG makes two claims: reallocate the step across states (the costate), and favour rare-but-good actions within a state. Each idea below is a principled version of one claim for a twin-Q pathwise-Fisher learner.

1. **Per-state equal-KL allocation (`--allocation equal_kl`).** The joint-KL natural step spends the 0.03 budget in proportion to each state's ‖g_s‖²_F⁻¹, which is rich-get-richer. The marginal-regret costate says to maximize Σ log success, i.e. to equalize. Normalize each state's natural direction so that every state's KL contribution is equal, then rescale to the joint KL. This is DG's cross-context reallocation with zero sampling noise and almost no compute: a per-row scale before the Fisher solve, using the analytic per-state Fisher.
2. **Epistemic optimism from the twins (`--u-optimism κ`).** U⁺ = mean(Q1,Q2) + κ·|Q1−Q2|/2 − baseline. Note the base uses the pessimistic min. Rare actions have wider twin spread, so this is DG's "rare and good" tied to actual uncertainty rather than to policy surprisal. It applies to pathwise (∇_a of U⁺) and to the tilt alike. Watch for overestimation feedback; it may need a target-side pessimism / actor-side optimism split (OAC-style).
3. **Tilt projection** (section above): an exact per-state KL-tilted target, moment-matched onto the Beta.
4. **Budget is the bottleneck?** 15.4k at 4M under a fixed KL of 0.03 per rollout. Test whether the actor is KL-starved: log the frozen-Q gain per unit KL across the line search. If gain is still roughly linear at the limit, a larger and better-allocated budget (ideas 1 and 3) is where the score is.

Neon: rank these against your derivation, kill the weak ones, and add better ones.

## Priority 1: the trust radius is a constant, and it binds every time

**Measured (job 1427, `mrg_astra_rank_pair_v1`).** Over 0–4M, budget utilization is 99.2–99.9% and acceptance is 100%. Each rollout runs two rounds at 0.03 KL apiece. The round-2 frozen-Q gain (0.136 / 0.152 / 0.158 by phase) nearly equals round 1 (0.134 / 0.158 / 0.177). The gain's MC SE is 25–350× smaller than the gain. The frozen critic therefore predicts large, roughly linear returns well beyond 0.03, and the step is set by an arbitrary constant, not by any property of the learner.

**What the radius should be.** The only reason to stop is that beyond some distance the frozen Q's prediction stops being true. That distance depends on the critic's validity around the data, so it varies across rollouts, across training and across states. The optimal step maximizes the *realizable* gain, i.e. a calibrated lower bound:

  s* = argmax_s  Ĝ(s) − κ·σ(s),

with Ĝ(s) the frozen-Q gain of the candidate at scale s along the natural direction, and σ(s) the critic's epistemic spread on the candidate's actions. The twin disagreement |Q1 − Q2| is free and already computed. An ENN or epinet head is the stronger version. Gain grows roughly as √KL, while epistemic spread grows as the candidate leaves the data's action support, so the optimum is interior and moves by itself. No KL constant remains. Joint KL is still logged, and a very loose hard ceiling stays only as a numerical safety guard.

**Calibrating κ without a new constant.** Use hindsight agreement, the classical trust-region ratio. After the next rollout and critic refit, re-evaluate the previous step's realized gain on the old states with the new critic. Call it ρ = realized/predicted, and set κ so that the LCB is a calibrated lower bound, i.e. the running quantile of the prediction error. This is the trust-region radius update with the critic as the model. Wrong predictions shrink the steps; accurate ones grow them.

**Per-state allocation follows from the same objective.** It is Σ_s [Ĝ_s(δ_s) − κσ_s(δ_s)] under a joint step. States where the critic is confident and the gradient is large take bigger steps, and uncertain states take small ones. This replaces the "equal-KL" idea in the ideation queue with a derived allocation. It also answers DG's cross-context question: the reallocation should follow *critic validity*, not surprisal.

**Delight's place in this.** The direction may be optimistic (DG/tilt favour rare, good actions), while the step length is pessimistic (LCB). That is the OAC-style split: optimism chooses where to look, and validity decides how far to trust the critic.

**Build order (Astra).**
1. `--trust lcb`: a geometric line search over scale, e.g. KL ∈ [0.01, 1], ~8 points, reusing the validation batch, maximizing Ĝ − κσ_twin.
2. Hindsight ρ logging, always on, then κ from ρ.
3. Per-state allocation.

Report the selected KL per rollout, ρ, and gain versus realized gain over time. The arms are the pathwise control and pathwise + LCB, each with its twin. Neon: derive σ(s) properly. Is twin disagreement calibrated enough, what is the right κ given ρ, and what is the per-state optimum in closed form under the local quadratic model?

## Synthesis: delight, regret, BAMDP, ENN and entropy (Claude; Neon, attack it)

**1. What DG buys in regret.** Under a step budget, softmax PG moves a rare action's mass in proportion to p(a)·U, so a rare good action escapes slowly. That is optimization regret: c·p(1−p) where the costate wants c(1−p). DG's gate restores the 1/p factor for rare-and-good actions and mutes rare-and-bad ones, which would otherwise spend the budget on noise. **DG has no information term.** It never prefers an action *because* observing it would resolve uncertainty. In BAMDP terms it approximates the optimization costate λ_θ and is blind to the epistemic costate λ_B (`docs/marginal-regret-brief.md`).

**2. Surprisal is a proxy for epistemic uncertainty (conjecture, to derive).** On-policy, the local data count near action a in state s is n(s,a) ≈ N(s)·π(a|s)·vol. For a count-based posterior, σ²_epi(s,a) ∝ σ²_alea/n(s,a), so log σ_epi = ½ℓ + const(s), with ℓ = −log π. DG's χ = U·ℓ is then ≈ 2U·log σ_epi. It is increasing in U and, for U > 0, increasing in uncertainty, which is the shape of a Bayesian acquisition function. **Hypothesis: DG is a policy-density stand-in for expected improvement, EI(s,a) = σφ(μ/σ) + μΦ(μ/σ), on a count-based posterior.** Policy density is a poor proxy for real epistemic uncertainty. It ignores generalization, which makes some rare actions well known. It ignores aliasing, which makes some common actions poorly known. It also ignores everything off-policy. **Neon: derive this exactly, including the gate/EI correspondence and where it breaks.**

**3. The principled replacement is an ENN critic, one uncertainty model used three ways.** Put an epinet on the twin-Q SALE features: Q_z(s,a) = Q̄(s,a) + E(s,a,z), giving μ and σ_epi per (s,a). Add an aleatoric head σ_alea. `cleanrl/sbopo/ppo_continuous_action_sbopo_epinet_v1.py` (`docs/sbopo-epinet.md`) already has a centred odd epinet with a wild bootstrap, plus episode-coherent indexed behaviour, scoring 9.6k at 1.16M. Reuse it; don't reinvent.
- **Direction (optimism, the λ_B part DG lacks).** Weight actions by a decision-theoretic acquisition, not by surprisal. The candidates are EI or posterior probability of improvement, which are "Bayesian delight", or IDS: minimize Δ²/g with information gain g ≈ ½·log(1 + σ²_epi/σ²_alea). IDS is noisy-TV-safe because σ_alea is in the denominator, which is exactly why the critic must predict aleatoric noise separately.
- **Step length (pessimism, Priority 1).** s* = argmax Ĝ(s) − κσ_epi(s), with κ calibrated by hindsight ρ, using the same σ.
- **Deep exploration (BAMDP and PSRL).** Act under one posterior sample per episode, via an index-conditioned policy π(a|s,z) or the SB-OPO episode index. Temporally consistent hypotheses give deep exploration, where per-step dithering cannot.

**4. Principled entropy.** Max-entropy (SAC) entropy is aleatoric: it is randomness for its own sake, set by a temperature. Bayes-optimal randomness is epistemic. Thompson sampling is probability matching, π(a|s) = P(a is optimal | data). As data accumulate it collapses where the posterior is sure and stays broad where it isn't. No entropy coefficient exists. Concretely, the policy target is the posterior-averaged tilt, π* ∝ E_z[π·exp(U_z/η)]. The marginal policy's spread then *is* posterior disagreement about the argmax. Its entropy stays high where the twins or epinet disagree about which action is best, and falls where they agree, and the KL/LCB step decides how fast to move toward it. This also replaces the "epistemic concentration brake": concentration is limited by the posterior, not by a brake.

**5. Ordering, smallest set of moving parts first.**
1. ENN plus aleatoric head on the rank_option base. Validate calibration: σ_epi predicts the hindsight error ρ of Priority 1, and the test is a reliability diagram. Everything else depends on this.
2. LCB step length using σ_epi. This is Priority 1, upgraded from twin disagreement.
3. Bayesian delight direction: an EI- or IDS-weighted tilt, against literal DG and the plain tilt.
4. Posterior-averaged tilt target and an index-conditioned policy for deep exploration. This is the biggest change and the most BAMDP-faithful.

**What would falsify this.**
- If σ_epi is uncalibrated (the reliability diagram is flat), arms 2–4 have no foundation, and the critic must be fixed first.
- If Bayesian delight ties literal DG, then the policy-density proxy was adequate on HalfCheetah, which is plausible since it is not exploration-hard. Then the gains must come from step length and allocation. Hopper/Walker2d are where information value should show.

## Hindsight trust radius (qsd_bayes_trust v1/v2) — live log

- v1 (one-point fit, job 1540/1543) and v2 (two-point half-scale fit, job 1542) both drive the per-round KL to the 0.5 ceiling within ~250k steps. ρ = 0.57–0.88 at KL 0.5.
- 1542 vs 1427 at matched steps: 150k 1,751 vs 857 · 250k 5,666 vs 3,407 · 350k 7,160 vs 5,284. By 350k, ε self-reduces to 0.42 as penalty_ratio rises (0.32 → 2.16).
- Risk: entropy collapses 2.2× faster (−6.67 vs −2.68 at 350k; concentration 52.6 vs 16.9).
- Pre-registered (Neon, blind), 1M | 4M:
  - qsd_hindsight2_v2: 11.2–12.8k | 16.0–17.8k
  - qsd_pmce_hind_v3: 11.0–13.0k | 17.5–19.8k
  - + posterior-risk metric (v4): 4M 18.0–20.5k

## Audit: where uncertainty enters, and where it should (Claude, 2026-12-16)

The score is `charts/episodic_return` of the training rollouts. Behavior is the benchmark, so every unit of exploration is paid for directly in score. Uncertainty is worth using only where it changes a decision.

| Decision | Current | What uncertainty should do | Gap |
|---|---|---|---|
| A. Data collection | Per-step i.i.d. Beta noise. Its scale is whatever greedy collapse leaves; it is blind to uncertainty. | Commit to one posterior hypothesis per env episode (Thompson / seed sampling, 16 envs = 16 concurrent hypotheses). Exploration is then temporally coherent ("deep") and spent only where hypotheses disagree. | **Largest.** Dithering random-walks; a gait needs coherent multi-step deviation. pm_ce (v3) matches the TS *marginal* per step but re-draws the hypothesis every step, so it is still dithering. |
| B. Improvement direction | ∇ E_π Q̄ (posterior-mean greedy) | Each hypothesis' policy is greedy on its own Q_z. The mixture over z *is* probability matching, with no η, no tilt and no K-sample bisection. | pm_ce is a per-step surrogate for this. |
| C. Per-step entropy | Collapses fastest under big steps (1542: −6.7 at 350k); bad for an exploration-by-noise agent | Under A, per-hypothesis policies *should* become near-deterministic. Exploration comes from z diversity, so collapse stops costing exploration and saves dithering cost in score. | Under A, entropy collapse becomes a feature instead of a bug. |
| D. Critic targets | min-twin pessimism; epinet target uses a' ~ π̄ | Q_z should be the value of hypothesis z's own policy (a' ~ π(·\|s', z)), so uncertainty propagates through that hypothesis' future choices. | Medium; needed so that A's hypotheses are self-consistent over time. |
| E. Step size | Global hindsight radius (v2) | Keep it. Per-state caution (SOCP) applies to the *mean* head, not to exploration heads. | Small once A lands. |
| F. Posterior scale | Raw epinet σ (untested) | Calibrated by the hindsight gate (scale_ratio). Under A, σ directly sets how far behavior strays from the mean, so mis-scale costs score both ways: too big executes bad hypotheses, too small reduces A to the current agent. | Must be closed before A can be trusted. |
| G. Replay priority | LAP on \|TD\| (mostly aleatoric) | Epistemic action-contrast priority | Small; later. |

### Design: posterior-indexed policy (v4, on v3's epinet)
- logits(s, z) = head(trunk([h, zs])) + OddHead_π([h, zs], z). The odd head is antisymmetric in z with a zero-init output, so z = 0 is exactly the mean policy and ±z antithetic pairs are mean-preserving to first order. The host mirror is unchanged; the odd head (width 64) runs in NumPy on the host for 16 rows.
- Behavior: each env holds z_e ~ N(0, I), redrawn at its episode reset, stored per transition. Actor states keep the z they were collected under, so the old law equals the behavior law exactly and the KL/Fisher machinery runs over (s, z_s) pairs unchanged.
- Objective: E_s E_{a~π(·|s,z_s)} [Q̄(s,a) + c·E(s,a,z_s)], pathwise and natural, with the same hindsight trust. c is the calibration factor from F (1 until the gate measures it).
- Epinet next action from π(·|s', z) (D).
- Diagnostics: per-rollout dithering cost Q̄(s, mode) − E_π Q̄(s, a) for mean and indexed heads; spread of behavior across z; per-z return dispersion across envs.
- Predictions: (1) 0–1M at or slightly below the hindsight2 arm, because executing hypotheses costs early; (2) entropy of each per-z policy collapses while the cross-z action spread tracks epinet σ; (3) 2–8M above hindsight2 and above pm_ce, with the gap growing as the mean policy converges. If the gate fails (σ uncorrelated with gain error), the arm is uninformative and should not run.

### Check 2026-12-16 (later)
- 1542 qsd_hindsight2_v2 was cancelled externally (not by autocull) at 1.506M with 13.87k (1427: 9.77k@1M → ~12k@1.5M). At cancel: ε 0.021, ρ −1.57, entropy −10.1, conc 106. The radius self-shrank below 0.03 as curvature took over, and entropy collapsed as predicted.
- 1555 qsd_epinet_fix_v4 (pathwise + hindsight; epinet only logged) is the hindsight replicate: 8.09k@500k vs 1542's 8.30k.
- EPINET GATE FAILED at ~780k: step-normalized slope spearman −0.05 (twin 0.26), ood/onpolicy 1.16, contrast/level 0.12. The indexed policy is not run. Belief update: at this budget the wild-bootstrap epinet is not a usable action-contrast posterior; twin disagreement is. Next arm: rank-1 twin SOCP allocation (v5).
- Perf session: q_sale_delight_fast_v1 at 3.6k SPS (limit 1, 8 threads) with early parity. Not yet worth porting.
- v5 qsd_ens8_socp_v5 (job 1570): an 8-head ensemble on a shared target (heads 0/1 = twin, clipped-double target from heads 0/1) plus 2x2 SOCP plus hindsight trust. Gate PASSED at 500k: step-normalized spearman 0.39 (twin 0.18, same run), bin_ratio 16.6, ood/onpolicy 4.06. SOCP is engaged with κ=0 (no first-order curse), λ_epi 10.2 and mean shrink 0.81. Return 7.5k vs 1555's 8.1k at 500k. Open question: does SOCP change the direction or only the scale?
- 1555 (hindsight replicate) vs 1427 at matched steps: 1M 10.3k/9.8k · 2M 12.8k/13.2k · 3M 14.5k/15.0k · 4M 14.9k/15.4k. The hindsight radius buys early speed only; late ε → 0.012 and entropy → −12. Belief: the late plateau is exploration-limited, not step-limited (to be confirmed by Neon's trust-log diagnosis).
- The perf session's fast_v1 is below parity (12.2k@3M vs 15.0k), so it is not ported.
- Next: v6 ensemble-indexed rollouts (discrete seed sampling over the 8 calibrated heads).
- Neon's diagnosis of 1555's late regime (2–4.6M, 157 rollouts): the ε collapse is REAL. The concavity is +8.2σ, g_real/g_real_half ≈ 1.33 (the exact quadratic peak), and the first-order curse is shrinking (slope_ratio 0.79 → 0.96). In physical action space, slope a_phys plateaus at ~13.6 from 2M while curvature B_phys rises 9.4× (78 → 730), and std shrinks to 0.046. 1427 collapsed into the same tube by 4M (conc 114). Mechanism: the policy narrows into a ±0.05 action tube, the critic has no support outside it, curvature spikes, and the trust region honestly pins ε. The plateau is support collapse, i.e. exploration.
- Pre-registered v6 (Neon, blind): indexed+twin_min at 1M 9.8–11.5k, 2M 13.5–14.8k, 4M 16.5–18.5k, z_mode_spread ≥ 0.05 at 2–4M, late ε 0.025–0.06. Indexed+ens_pess at 4M 17.5–19.8k. Falsifiers: z_mode_spread < 0.02 at 2–4M means the head froze; 4M < 15.5k with spread > 0.08 means the 15k ceiling isn't exploration.

### Check (v6 at ~0.5M)
- v5 1570 (ens8 + SOCP + hindsight) fell behind: 1.5M 10.4k vs 1427 12.0k and 1555 11.8k (≈ −1.5k, outside the ~1k band). Cancelled at 1.88M. Confounded by the two known calibration bugs (early λ_epi poisoning, κ debt), which are fixed in v6. Open: is SOCP itself harmful? v6 carries SOCP on its mean head.
- v6 at 500k: indexed 8.20k, indexed+pess 8.95k vs 1427 7.59k / 1555 8.09k / v5 7.59k. head_spread 0.12 (prediction ≥ 0.05 at 2–4M), per-head return spread 1–2k (exploration tax visible), pess_beta 0.09.
- 1555 at 5.7M: 15.9k, still climbing slowly past 1427's 15.4k@4M.
- Perf session: fast_v3b is near parity (1M 9.7k, 2M 13.0k, 3M 14.1k vs 15.0k); fast_v4 fails its own tests. Its fused kernels are specific to the twin critic, so nothing ports to the K-head ensemble yet.

### Check 2026-12-16: v6 pess vs no-pess, v7 launched
- Matched step ~660k: 1584 (indexed+pess) 10.18k, 1583 (indexed only) 8.56k. 1583 was cancelled as dominated, so pess is now the default for every arm.
- 1555 (hindsight replicate) plateaued at 15.8k@5.9M (2M 12.8k, 4M 14.9k).
- Neon's pre-registered v7 predictions:
  - 1596 socpfix: 1M 11.5-13k, 2M 15-16.8k, 4M 18-20.5k; cg_res 0.03-0.06.
  - 1597 fisher: 1M 11.2-12.8k, 2M 14.5-16.3k, 4M 17.2-19.5k.
- IDS head selection (Neon Sect. 11) is gated. The lag-1 autocorrelation of demeaned head returns is about 0 (1583 -0.002, 1584 +0.18), and flips self-cure within 1-2 rollouts. Build it only if p_explore < 0.7 or the flip tax persists past 1M.
- Why pess wins (Neon, from logs): the gain is not anti-overestimation.
  - ens_pess subtracts 5-9x less penalty on visited states than twin_min (0.04 vs 0.41 at 0.3-0.5M). twin_min was dragging Q about 17% low while rho >= 1.
  - The out-of-distribution penalty is about the same in both (ood/vis 3.7).
  - Averaging the 8 target heads cut target variance (EV 0.916 vs 0.811).
- Per-head bootstrapped targets are rejected: they re-create the γ=0.99 eigenmode trap.
- If head_spread collapses, the fix is actor-side Q_k^cal = Qbar + c_cal(Q_k - Qbar), with c_cal = EMA RMS(dG)/EMA RMS(σ_ens).
- Neon's head_spread predictions for 1584: 2M 0.070-0.105, 4M 0.050-0.085.
  - Trigger for Q_k^cal: head_spread < 0.045 at 2M, or a 15-16k stall with ood/vis > 3.

### Reset 2026-12-16 (user: kill all, principled + fast)
- All runs cancelled. The K=8 runs measured 362-374 SPS, against twin 1352, and the update phase is about 70% of wall time. v8 is being built as a speed-only rewrite of v7 (same math).
- Rejected: the broad-proposal M-projection. It relies on the critic's extrapolation to out-of-distribution actions.
- Accepted: c_cal on a gain-spread basis, RMS(dG)/RMS(Std_k G_k), predicted 1.6-2.4. Tests are in tests/test_qsd_opt_v1.py.
- Late-plateau diagnosis (1555/1427, 4-6M): the policy is not trapped. slope_ratio is 1.11, rho 0.65, and return is still +500/M. The step is throttled instead:
  - B_phys reaches about 850, so eps = 0.0095 and da is about 0.006 per round;
  - CG residual degrades with concentration (0.054 to 0.12-0.19).
- New hypothesis: KL/Fisher is the wrong trust metric for a pathwise actor. KL charges a mean shift 1/σ², but the off-policy TD critic has no importance-sampling validity to protect. Candidate fix: a pathwise displacement metric, G = E[J_a' J_a] over CRN Beta rsample noise, so radius and curvature are in action units. Test: B_phys·std² should stay about constant while B_phys rises 9x.
- Displacement-metric red-team (Neon, 1555 logs): B_phys·std² is NOT constant. It rose 5.1x over 0.5-6M while B_phys rose 14x, so curvature is partly real (gait ridge, Q growth).
  - Pure W2 is rejected for two reasons. Its logit conditioning is 2x worse than Fisher's (cond ∝ 4·conc). And σ = 0 sits at finite distance, so σ collapses within a finite step.
  - Adopted: W_mix = 0.5·da² + (dlogσ)², i.e. Euclidean in the mean and geodesically complete in log-scale. Logit condition number is 2.5 against Fisher's 403 at conc 150, and it is closed-form with no Monte Carlo draws.
  - Predictions, opt_wmix vs opt_fisher: cg_res 0.005-0.025; returns 1M 11.5-13k, 2M 15.5-17.2k, 4M 18.5-21k (+0.8-1.8k).
- opt_v1 design, settled with Neon's dimensional analysis:
  - SOCP on a W_mix base needs no formula change. ratio·Σ_g carries W's units exactly, and κ is unit-free, so the objective stays invariant under Q→aQ, D→g²D and σ→cσ.
  - Calibration EMAs move to an e_full-free form, which avoids lag when eps shrinks 100x.
  - Distillation is measured in D_mix, so the budget stays additive in one unit.
  - Pre-registered calib/c_cal at 1M: wmix about 2.3, fisher about 1.9.

### Check: opt_v1 at ~530k (1637 wmix, 1638 fisher; both 8M, ~660 SPS)
- Returns: wmix 8.38k@523k, fisher 9.39k@540k, against 1584 at about 8.6k and 1427 at 7.6k@500k.
- Mechanism, last 100k:
  - Fisher: eps is pinned at the 0.5 cap (the hindsight optimum is above it), penalty_ratio 0.65, da 0.018, std 0.075, conc 75.
  - wmix: eps collapsed 0.17→0.014, penalty_ratio 9.1, slope_ratio 1.9, da 0.023 (no larger physical step than Fisher), std 0.15 (2x wider), conc 33.
- Reading: W_mix flips the mean:log-scale pricing. Fisher's ratio is 1/(2σ²) ≈ 44 at σ=0.15, W_mix's is 1/2. W_mix's single radius is set by the stiff mean direction (penalty 9), which throttles σ to |dlogσ| ≤ 0.12 per round. σ then lags and the dithering cost hits return.
  - The equilibrium σ is metric-independent; only the path speed differs. So this is a one-radius-for-two-curvatures problem, not "W_mix is wrong".
- Both arms: c_cal 2.0-2.45 (Neon predicted wmix higher; observed lower), cg_res 0.05 for both (W_mix did not reduce it; the predicted 0.005-0.025 is falsified so far), ens_spearman 0.65.
- Neon's Newton theorem settles the metric. For a quadratic critic under a location-scale policy, -∇²J in (μ, logσ) = h·diag(1, 2σ²). That is hσ² times the Gaussian Fisher, so the natural step IS the Newton step, and the mean:scale ratio 1/(2σ²) is exact.
  - W_mix was 1/σ² off (about 44x) in the wrong direction. That explains the lagging σ and the 3x dithering (dither/indexed 0.83 against 0.28).
  - A block-metric hindsight fit is unidentifiable: SNR(B_σ) is about 0.04.
  - cg_res is limited by the network Jacobian, not the output block.
  - Decision: 1637 (wmix) cancelled. Fisher is the metric; W_mix and block metrics are dead.
- Neon's pre-registered numbers for 1638: 1M 12.0-13.5k, 2M 15.5-17.3k.
- 1638's eps pin was genuine at 160-390k (eps* 1.6-2.9, e_full/e_half about 4, so the quadratic model holds). From 410-560k the pin came from EMA lag (penalty_ema decay 0.9, about 100k lag). It unpinned on its own at 573k (eps* 0.35-0.45).
  - The 0.5 cap is principled: it is 1 nat per rollout over 2 rounds. Single-rollout IS ESS is e^-2 there and e^-4 at 1.0. No cap-lift run.
- Open: the EMA lag on penalty_ema (decay 0.9) could be fixed with a lag-free estimator.
- Exploration-tax decomposition for 1638 at ~600k (Neon):
  - σ-dithering costs about 560 pts; z ≠ 0 hypotheses cost about 250-350 pts.
  - What z buys: bin_ratio 36 against 15, ood/vis 3.0 against 5.4, penalty_ratio -25%, all against the z=0 run 1570.
  - IDS p* is 0.77 at 600k, so the build stays gated.
- Next hypothesis (mine): σ-free behavior. head_spread (0.22) is already about 3x std (0.075), so z, not σ, supplies the action coverage. Executing μ(s,z) would remove most of the 560-pt dither tax while keeping coherent per-episode exploration. Sent to Neon for red-team.
- v8 (a speed-only rewrite of v7) is 2.0x faster solo (2180 against 1090 SPS) with exact parity. The gains:
  - an analytic cached Fisher product, 15 → 2.9 ms per CG iteration;
  - a fused single-backward gradient loop;
  - a forward-mode encoder Jacobian;
  - hoisted state terms.

  The remaining gap to the twin (4380 solo) is fp32 compute on RDNA4. Options to close it: 3xfp16 emulation, or a K-batched Triton critic.
- Next: opt_v2 = opt_v1 semantics (Fisher only; W_mix dropped) + v8 speed + `--behavior {sample,mean}` for the σ-free behavior test.
- σ-free behavior red-team (Neon):
  - No behavior log-prob consumers.
  - Units correction: head_spread is a 6D L2 norm. z is 62-72% of behavior action variance past 200k (about 0.105/dim, matching TD3's 0.1).
  - Cold start: IndexHead ≡ 0 for rollouts 1-2, so keep those stochastic.
  - Pick variant (a), pure μ(s,z_e).
  - Predicted vs 1638: +300-700 at 1M, +300-800 at 2M, +200-700 at 4M; conc +10-25%, action_rank 3.5-5.2.
  - Falsifiers: action_rank < 2.5, or slope_spearman down by more than 0.15 together with rho down by more than 0.15.
- 1638 is at 11.93k@1.1M (Neon's 1M band was 12.0-13.5k, so it sits at or just below the low edge).
- Lag-free trust estimator (Neon), for opt_v3:
  - A 2D probe-space Kalman filter on z = [G_full/G_hat, (r1/rh)G_half/G_hat] with H = [[1,-r1],[1,-rh]].
  - R is full 2x2, since common-mode refit correlation is 0.91-0.96. R and Q are estimated by causal expanding-window EM. MC SE is 45x too small to serve as R.
  - The radius is the truncated-Gaussian Bayes optimum, r* = A_+/(2B_+), using Mills-ratio posterior means under B ≥ 0.
  - Causal backtests: rho RMSE -11.5% on 1638. It unpins at 475k against 573k under the EMA, where the RTS oracle has overstepping beginning, with zero chatter at 160-395k.

### Pivot to the fast engine (2026-12-16)
- The perf session's fast_v6/v7 runs at about 15.7k SPS against our 1.2k, roughly 13x.
- The plain twin astra_qd_twin_v1 scored 10.25k@1M and 14.24k@2M, which beats 1638 (11.38k / 13.5k). Our method's behavior score does not yet beat the plain twin.
- Builds:
  - qsd_fast_v1 = fast_v6 + Kalman hindsight trust;
  - qsd_fast_ens_v1 = fast_v6 with a K=8 ens_pess critic in Triton.
- 1638 diagnosis (Neon): the mean policy is at about 14.5-15.3k (median 14.45k), with about 1.35k of behavior tax. The tax splits into:
  - tail flips from c_cal inflating to 3.8 under unbounded Gaussian z (about 725);
  - σ-dither (about 630);
  - the share<0.5 bang-bang radius bug, which caused 4/6 rho crashes.

  Fixes (opt_v3): continuous share_ema, centered c_cal, sphere-normalized z. Critic quality is the best yet (spearman 0.80, EV 0.982).
- 1664 (behavior mean) vs 1665 (sample) at 250k: 3.06k against 4.14k.
  - mean: std 0.25 against 0.146 (σ not shrinking because it is never executed), head_spread 0.68 against 0.43, action_rank 2.5 against 2.2.
  - Judge at about 700k; cull if it is still more than 0.5k behind.
- Fast-engine ablation ladder (Neon); 8M per rung, scored on behavior last-20, SOCP off:
  - R0: fast_v6, existing at 15.4k@8M.
  - R1: +Kalman trust (qsd_fast_v1). Predicted +0.3-0.8k at 1-2M.
  - R2: +K=8 ens_pess (qsd_fast_ens_v1). Predicted +0.4-1.2k at 8M.
    - Gate: slope_spearman > 0.35 and ood/vis > 2.
    - If calibration fails, stop and skip R3-R5.
  - R3+R4: indexed sphere-z with centered c_cal, plus behavior mean (a coupled pair). Predicted +0.8-1.8k at 4-8M.
  - R5: IDS split. Skip it if med − mean < 200 and flips < 2%.
- 1664 (behavior mean) 8.40k against 1665 (sample) 9.79k at 556k; both cancelled.
  - σ-free behavior is FALSIFIED as built. The executed policy ignores σ, so σ never shrinks (0.25 against 0.15), and the mean-action data lag.
  - Both slow runs were also starving the fast engine: qsd_fast_v1's critic phase took 17s against 0.7s solo.
- qsd_fast_v1 (job 1673, fast_v6 + Kalman trust): 6.71k@300k, 8.54k@500k, 9.42k@700k, against fast_v6 5.30k@300k and 8.85k@700k.
  - Rung R1 looks positive early: eps 0.5 → 0.30 by 700k, kf_A 1.05, kf_B 0.96.
- Mechanism of the behavior-mean failure:
  - At 48k, head_spread was 0.03, so mean-only actions gave the critic no σ-radius coverage. Q went flat across the ball (dither_m 0.03 against 0.4), so ∂σE[Q] ≈ 0 and σ stalled.
  - The cascade followed: rho fell, eps stalled, c_cal hit 4, head_spread reached 0.73, and episodes flipped.
  - action_rank was only 2.1-2.6/6 in both runs, so z excites about 2 of 6 dims.
  - Ladder update: drop standalone behavior mean, and fold the deterministic μ(s,0) into the IDS split for exploit envs only.
- action_rank 2.2/6 is not an artifact.
  - The K=8 Wishart(df=7) participation-rank ceiling is about 3.0 at the population level, about 2.7 with the M=16 diagnostic sample, and about 2.45 with Beta saturation. Observed values are 85-92% of that ceiling.
  - IndexHead stays unchanged. K=16 is a later option (predicted +0.1-0.4k).
- R1 qsd_fast_v1 (1673) beats fast_v6 at every matched step: 10.27k/13.55k/14.09k at 1/2/3M against 9.93k/12.20k/13.40k. It is at 14.95k@4.9M.
- R2 qsd_fast_ens_v1 (1679; K=8 Triton, ens_pess, no Kalman trust, about 7.1k SPS under load) reached 7.05k@500k against v7b's 6.58k.
- Next is R2' qsd_fast_ens_v2 = ens + Kalman, with one shared probe feeding both the radius and β.
- R2' qsd_fast_ens_v2 (1681): ens + Kalman with one shared probe. Reached 8.93k@500k, against fast_v1 8.54k and ens_v1 7.05k. eps 0.30 at 0.8M, β 0.11.

### Fast ladder readout
- R1 qsd_fast_v1 FINAL: 16.03k@8M against fast_v6's 15.36k (+0.67k). It led at every checkpoint: 1M +0.3k, 2M +1.35k, 3M +0.7k, 4M +0.47k, 6M +0.28k.
- R2 qsd_fast_ens_v1 (K=8 ens_pess, fixed trust): 16.25k@6M against fast_v6's 15.17k and fast_v1's 15.45k at 6M. Its last-20 has a CI of ±1.2k, so flips are present.
- R2' ens_v2 (ens + Kalman): 10.50k/11.99k/14.04k at 1/2/3M, so it dipped at 2M. The Kalman eps reached 0.014 by 3M, the same as fast_v1.
- opt_v3 (slow engine, all fixes) at 12.11k@1M, the best 1M yet: c_cal 2.6 and index/return_std 339, against 1638's 1-2.5k. The sphere-z and centered-c_cal fixes are working.
- Next: R3 qsd_fast_ens_v3, the indexed sphere-z actor in the C rollout engine.
- ens_v2 2M dip, per Neon: half a 10.8% flip burst, half a real 1.6-1.9M stall.
  - In the stall, a low-rho cluster pulled kf_A down to 0.53 and eps to about 0.01 for 330k steps.
  - Both ens runs flip 2.5-3x more than twin_min.
  - Root cause is β = EMA[G_hat − G_real]/EMA[σ_level]. It double-counts Kalman's B·r², and dividing a gain error by a level std leaves β at about 0.03, 15-25x weaker than twin_min's implicit 0.58.
  - Fix: β = max(0, 1 − kf_A)/EMA[σ_Δ/G_hat], which is radius-invariant and in gain units. This is ens_v3; the indexed actor moves to ens_v4.
  - Predicted for ens_v3: flips 2-4%, 14.2-14.8k@2M, 16.8-17.8k@8M.
- ens_v3 (job 1683; split-β only) reached 9.15k@500k against ens_v2's 8.93k, at 6.0k SPS interval. At 500k kf_A > 1, so β is clamped to 0 (the critic is not optimistic yet). Watch whether β engages as A drops below 1 around 1-2M, and whether the flip rate falls.

### 8M finals on the fast engine (last-20 mean, ±CI)
- Final 8M scores:

  | Run | Final 8M |
  |---|---|
  | fast_v6 | 15.36k ±0.16 |
  | fast_v1 (Kalman) | 16.03k ±0.09 |
  | ens_v1 | 16.07k ±1.91 |
  | ens_v2 | 15.84k ±0.54 |
  | ens_v3 (split β) | 16.19k ±0.23 |

  Every non-baseline variant sits at 15.8-16.2k, about +0.5-0.8k over fast_v6. The asymptote is shared.
  - ens_v3's split β fixed the flip variance: CI ±0.23 against ens_v1's ±1.91. β was 0.61 by 2.5M.
  - ens_v3 also had the best 1M of the fast runs (11.66k).
- The slow opt_v3 (indexed sphere-z, all fixes) is the best curve to 3M: 12.11k / 14.76k / 15.38k at 1/2/3M, against ens_v3's 11.66k / 13.41k / 14.03k. This is the first evidence that indexed exploration helps.
- ens_v4 (fast indexed, job 1691) is running.
- Open problem: the ~16k late plateau shared by all variants.
- Neon's diagnosis of the 16k asymptote: unimodal z=0 corridor lock-in.
  - Ruled out: buffer, critic capacity, a γ/policy-class ceiling (opt_v3 reached a 16.23k median at 3.3M), and Kalman conservatism.
  - Evidence: late fast runs crawl inside a ±0.042 tube. kf_B climbs to 5.6, eps to 0.006, and da to 0.005 per round. Return converts only 5-13% of the realized gain, and cg_res is 0.16-0.21.
  - opt_v3 at 3.3M by contrast: kf_B 2.84, eps 0.065, q_mean 1675.
  - Test is ens_v4 (1691). Predicted: kf_B < 3.5 and eps > 0.025 at 3-4M; 1M 11.8-12.6k, 2M 14.5-15.5k, 4M 16-17k, 8M 17.0-18.2k.
  - Falsifier: eps stays > 0.025 and mean shift > 0.03, but it still flattens at 16-16.5k. That would point to γ/representation as the next suspect.
- ens_v5 = ens_v4 + IDS split (stochastic explore envs, deterministic μ(s,0) on exploit envs) is being built.
- CG precision does not matter for score.
  - Partial correlations of cg_res with rho, kf_A and a_real are about 0 (n=244, 4-8M, both runs). High-cg_res rollouts even have fewer rho<0 crashes, because the truncated Krylov solve acts as implicit regularization.
  - Decision: no K-FAC or preconditioner. Possible speed lever later: fewer CG iterations (a_hat is within 2% of converged long before 120).
- ens_v5 (IDS split, 1696) CANCELLED at 343k: 4.86k@300k, against v4's 7.09k and v3's 7.66k.
  - IDS p* = 0 from the start: Δ0 0.009 against Δ_ens 0.29 (c_cal near its cap of 4 makes the indexed policies very regretful). So 15/16 envs ran deterministic μ(s,0), and 1664's σ-starvation failure repeated.
  - Lesson: this IDS objective has no term for the critic's need for stochastic data, so it is not usable as specified.
- ens_v4 (1691) against v3 at matched steps: 2M 13.30k vs 13.41k; 4M 14.77k vs 14.45k; 5M 15.64k vs 14.58k. A modest late lead.
- The SLOW opt_v3 (1674) leads everything: 4M 16.27k, against ens_v4's 14.77k. That is a 1.5k gap between nominally similar algorithms on the two engines.
- The fast-engine gap is explained by three parity bugs inherited from fast_v6. They affect every fast run (fast_v1, ens_v1-v4):
  1. fp16 Q readout (eval_heads_from_terms): once q_mean > 1024 (at 1M), about 87% of per-head paired gains quantize to 0 and σ_Δ inflates 2.2x. This corrupts the Kalman z, c_cal and the targets.
  2. LAP priorities use atomic_max, which never lowers a priority. priority_ess is a constant 43,370, i.e. a uniform buffer.
  3. zs_smart_tau_start pins tau at 0.25 from 1.015M, so actor_encoder_lag is 2x.
  - SOCP, rank-credit, CG fp16 and the batching were ruled out.
  - ens_v6 = ens_v4 + the three fixes. Predicted: 14.5-15.2k@2M, 15.8-16.6k@4M, 17.0-18.2k@8M; priority_ess about 38k, c_cal 2.6-2.9.
- ens_v4 FINAL: 16.18k@8M (window 16.27k), the same as ens_v3's 16.19k. The indexed z on the buggy fast engine gave no 8M gain. opt_v3 (slow) is at 16.71k ±0.10 at 5.9M. ens_v6 (bug fixes) is being built.
- ens_v6 (job 1705; ens_v4 + 3 fixes): 11.51k@1M (v4 11.39k), 12.31k@1.2M; priority_ess about 38k (live). Distill tau mean is 0.27, so check whether something else still pins it. A no-index attribution run is coming.
- The bug fixes WORK. Matched-step scores (1M / 2M / 3M / 4M):

  | Run | 1M | 2M | 3M | 4M |
  |---|---|---|---|---|
  | ens_v6 (indexed + fixes) | 11.51k | 14.76k | 15.76k | 15.94k |
  | ens_v6_noindex | 10.78k | 12.86k | 15.47k | 15.46k |
  | ens_v3 | 11.66k | 13.41k | 14.03k | 14.45k |
  | ens_v4 | 11.39k | 13.30k | 13.06k | 14.77k |
  | opt_v3 (slow) | 12.11k | 14.76k | 15.38k | 16.27k |

  - The fixes add +1-1.5k at 3-4M.
  - Indexing on top of the fixes adds +1.9k at 2M and about +0.5k at 4M.
  - ens_v6 now matches the slow opt_v3 at 4x the speed, inside Neon's 2M/4M bands.
  - Current last-20: ens_v6 16.44k@5.9M, noindex 16.18k@4.2M.
- opt_v3 (1674) was cancelled externally at 7.29M with 16.52k (6M 16.59k).
- ens_v6 (1705) reached last-20 16.80k@6.08M, matching opt_v3.
  - Indexing broke the corridor lock-in at 4-5M: eps 2.4x and g_real 1.6x higher than noindex. Both runs then decelerate onto a shared ridge of about 17.0-17.2k (std 0.041, kf_B 4.5).
- Arms launched on ens_v6, with Neon's predictions:

  | Job | Arm | Predicted 8M | Hypothesis |
  |---|---|---|---|
  | 1708 | gamma 0.995 | 18.0-19.0k | γ=0.99 underweights late cruising |
  | 1709 | actor_width 256 | 17.7-18.7k | the 64-unit actor bottleneck |
  | 1710 | K=16 | 17.4-17.8k | |

### ens_v6 arm readout (2026-12-17)
- ens_v6 (1705) finished at 16.20k last-20 (±1.4k, oscillating at the end); noindex (1707) finished at 15.76k. Both are below Neon's predicted 17.0–18.2k: the ridge holds.
- g995 (1708) trailed at every milestone (4M 15.11k vs 15.94k) and was cancelled at 5.7M (16.27k). Hypothesis falsified with kf_A healthy (1.04).
- k16 (1710) leads modestly: 4M 16.12k vs 15.94k; 5M 16.55k.
- aw256 (1709) crashed: the indexed C rollout has scratch fixed at width 64 (h2[64]). ens_v7 is in progress with a width-generic rollout.
- critic/pess_beta = 0 for the full run in all arms (kf_A > 1 ⇒ β = max(0, 1−kf_A)/… = 0). The pessimistic target never activates, so effectively the target is Q̄. Neon is tasked with deriving HL-Gauss + latent dynamics and checking whether the end-of-run variance is an instability.
- Neon §12: the end-of-run ±1.4k is one 2.6k flip in the last-20 window (other 19 = 16.91k; 7–8M mean 16.70k, 1.5% flips). From now on, report the 7–8M mean alongside last-20. Plateau mechanism: kf_B climbs from 2.1 to 6.5 as the scalar Huber fits a ~1750 offset against ~0.03 action contrasts. Next: ens_v8 with signed-sqrt HL-Gauss (`--critic-dist hlgauss`, predicted 7–8M mean 17.2–18.2k; falsifier: kf_B ≥ 4.5 at 5–7M and mean ≤ 16.9k) and an H=4 zsa latent prior (`--zsa-horizon 4`, predicted 17.0–17.8k), run as split arms. Build is in progress.
- k16 (1710) was cancelled at 7.0M. In matched 1M windows it equals ens_v6 (last-100 16,556 vs 16,560; the "lead" was flip sampling in the last-20 window). Mean kf_B differs by −0.2% over 1–7M and gain_err_rms_centered is unchanged; only kf_sB (probe jitter) drops 20–35%. So more than 90% of critic gain error is shared across heads, and K=8 is saturated. kf_B grows because a_t halves (B_phys is flat at ~1.36). Added HL gate: at 2–3M, gain_err_rms_centered < 0.60 (vs 0.77). If HL doesn't move it, the bottleneck is the encoder (ms4) or actor capacity (aw256).
- Neon σ-invariance theorem: under a quadratic Q, both da* = g_a/H_act and G* = g_a²/(2H_act) are independent of std. The rise in kf_B is physical curvature: H_act rises 2.8× (ens_v6) and 6.3× (noindex/fast_v1), while the log-std equilibrium keeps B_phys = H_act·std² flat. Indexing halves H_act ⇒ a large share is critic-refit curvature (H_refit). Rejected: changing the policy metric, and a concentration floor (predicted −300 to −700). Levers: critic/encoder (v8) and actor capacity (aw256). New tags: trust/g_a and trust/H_act.
- ens_v7 (width-generic indexed C rollout v2; tests pass, bitwise to v1 at width 64). aw256 job 1712: 1M 12.49k / 2M 15.13k / 2.5M 15.90k vs ens_v6 11.51k / 14.76k / 14.92k. It leads early at ~17% lower SPS (actor update 2.62s vs 2.09s). Neon's aw256 prediction: 7–8M mean 17.7–18.7k; falsifier ±300 with no lift in g_a.
- Neon on H_refit: across 4–8M, H_real is 100% positive (median 619 for ens_v6 vs 1166 for noindex). Mechanism: Std(∇²_a e) ~ σ_e/σ_data². Caught a flaw: kf_A is biased upward because g_hat is nonlinear in r, which can mask a ~30% linear overestimate and pin pess_beta at 0. Added the g_hat_half → H_old diagnostic to v8. TD3 target smoothing rejected (predicted to worsen H_act). Candidate ens_v9 (gated on H_refit > 0.5·H_act): a target-anchored action-contrast consistency loss, y_off(s,a') = Q_targ,k(s,a') + sg[y_shared(s,a) − Q_targ,k(s,a)], with a' ~ π(s); no tuned constants and zero stationary bias. Predicted H_act 6–7M: 350–550, +0.4–1.0k.
- aw256 (1712) vs v6 matched windows: +513 / +518 / +494 at 1–2 / 2–3 / 3–4M. The lead is capacity: g_a is +20% at 3–4M and std is 29% tighter (less dithering), with cg_res 0.18 → 0.14. But H_act hits v6's 7M wall at 3.75M (1110 at 3.5–4M), consistent with H_refit ~ σ_e/σ_data² (predicted ratio 1.71×, measured 1.59×). Neon's aw256 7–8M prediction: 17.1–17.6k. Since G* = g_a²/(2H_act), a critic fix pays about 1.44× more at aw256, so the v8 arms run at aw256 on a v7 base (reference 1712).
- Check 00:47: aw256 (1712) last-100 is 17.06k at 6.93M vs v6 final last-100 16.56k. That is the new best fast-engine run, inside Neon's 17.1–17.6k band. The perf session has landed nothing new. v8 (hl/ms4 at aw256) is still being built; 5 slots are idle.
- aw256 (1712) final: last-100 16.85k (peak 17.06k at 6.9M). Below Neon's 17.1–17.6k band; still the best fast-engine run, +0.3k over v6.
- ens_v8 at aw256, both arms cancelled:
  - hl (1715): 2M 13.78k / 4M 15.43k / 5.1M 15.68k vs 1712's 15.13 / 16.29 / 16.73k. gain_err_rms_centered fell to 0.37 (gate passed), g_a 15.2 (2× higher), but H_act is 4.3k (vs ~1.1k), kf_B 4.49, H_old 1.5k. HL sharpens the critic's action contrast, but the curvature rises even more ⇒ net loss of about 1k. Falsified at its 4M band (16.3–17.0k).
  - ms4 (1716): 2M 11.79k / 4M 13.12k, about 3k behind; dead. H_act 923 and g_a 8.2, but much slower learning.
- Neon §13: comparing raw probes, H_old/H_new_raw ≈ 1. Refit adds roughly zero net curvature; what it destroys is first-order slope: A_new/A_old = 0.51–0.75, a hidden 25–49% linear optimizer's curse. HL lost because unclipped CE overfits a rough Q surface (g_a and H_old both inflate, α² = 0.26). v9 spec fixed to decouple the contrast term: Huber((Q(s,a') − sg Q(s,a)) − sg ΔQ_targ). The shifted form double-counted e_on and was Huber-masked on 66% of rows. v9 predictions: 2M 14.8–15.5k / 4M 16.4–17.0k / 8M 17.1–17.8k; cancel if gerr(2–3M) ≥ 0.55 or 4M < 16.0k. Queued v10: feed 1 − A_ratio into pess_beta.
- Neon §14 (v10): for a slope curse the principled fix is per-state empirical-Bayes/Wiener shrinkage of the mean-row actor gradient, w_s = ρ/(ρ + (1−ρ)·v_s/v̄), where v_s is the ensemble variance of the action contrasts and ρ = EMA A_new/A_old. Target pessimism addresses level overestimation instead (a secondary arm). v10_js is being built on v7 at aw256, in parallel with v9. Predictions vs 1712: 4M +0.3–0.8k, 8M 17.2–17.8k; falsifier: ΔA_ratio ≤ 0.02 or js_ess > 0.95, and trailing at 4M.
- Neon on composing v9 and v10: the two handoffs are self-calibrating (a higher ρ from v9 softens the v10 shrinkage); predicted 60–80% additive. Watch for a falsely high ρ if v9 only makes refits sticky: at 1–2M require A_ratio up AND gerr < 0.55, td_rms not above 1712's (11.5), and return ≥ 14.8k at 2M.
- v9_cc job 1723 (aw256, decoupled contrast loss, Triton stacked 2× rows; --no-contrast-consistency is bitwise v7). At 700k: level with 1712 (10.25k vs 10.05k). contrast_abs_err 0.56, huber_lin_frac 0.13 (Neon wanted < 0.10), |target contrast| 1.0, against Neon's assumed 0.1–0.3. Note: the v8 file was retrofitted with fused ms kernels after its runs were cancelled; this affects no recorded results.
- v9_cc (1723) cancelled at 2.1M: 2M 12.18k vs 1712's 15.13k (−3k); gerr 1.38 (gate 0.65), A_ratio 0.76. The contrast anchoring damped g_a growth by 28% without lifting the slope ratio. Falsified. v10_js is running as job 1724.
- v10_js (1724) cancelled at 2.1M: 1.5M 13.77k vs 14.37k, 2.1M 14.21k vs 15.13k@2M. ρ_lin fell to 0.58, js_ess 0.93, std rebounded +42%. Neon: ensemble gradient spread scales with local leverage, so any state reweighting decreasing in v_s/v̄ moves KL away from high-leverage contact states. Cross-state variance reweighting is retired (along with SOCP).
- Neon's audit of 1712: it was still climbing at 8M (+400/M; 7.5–8M mean 17.22k, median 17.43k), so last-100 16.85k caught flips. The bottleneck is UTD: 1024 critic updates per 16k steps (UTD 0.0625); critic time is 11% of wall time; abs_td is flat at ~3 and td_rms rising over 3–7M; actor round 2 still gains as much as round 1. Submitted on v7 with no code change:
  - 1725 utd4: --num-steps 512 --history-span 8 --history-decay 0.7071 --critic-updates-per-rollout 2048. Same replay window, 4× critic UTD, 2× actor rounds per env step. Prediction: 2M 15.6–16.3k / 4M 16.9–17.6k / 7–8M mean 17.8–18.8k; at 3–4M abs_td ≤ 2.3, gerr ≤ 0.42. Falsifier: 2M < 15.0k with abs_td ≥ 2.8 ⇒ the critic is width-limited.
  - 1726 cutd4: --history-span 8 --critic-updates-per-rollout 4096 (critic-only UTD 4×; the replay window also doubles at decay 0.5).
- Contingency plan for critic_width=512 (Neon): an in-CTA 2×256 output-tile loop keeps v7's LDS/VGPR budget on gfx1201 (64 KB LDS). The dW+Adam grid becomes (K, 208). Must fix the hdim==zs_dim slicing assumptions in precompute_ensemble_state_terms, eval_heads_from_terms and _eval_target_chunk. Build only if the utd4 falsifier fires (critic width-limited).
- Check: cutd4 (1726) is at 14.11k at 0.95M vs 1712's 12.49k at 1M (+1.6k). Submitted cutd8 (critic updates 8192, span 8) to map the UTD curve.
- 2M audit (Neon): the critic was UTD-starved, not width-limited (4× critic UTD cuts abs_td by 45% and td_rms by 43%), so the width-512 plan is shelved. cutd4 (1726) led by 2.45k at 1M, then stalled at 2M (15.31k, tied with 1712): a sharper critic raises H_act to 1328 and kf_B to 4.6, and with only 2 actor rounds per 16k steps the actor can't exploit it. cutd8 (1727) showed the same choke, harder. Both cancelled. utd4 (1725), with 2× actor cadence, is at 15.29k last-100 at 1.47M (median 15.95k) vs 1712's 2M 15.28k. Hypothesis: actor update cadence per env step is now the binding constraint. New arms:
  - utd4_ns256: num_steps 256, span 16, decay 2^-1/4, 1024 critic updates per rollout (critic UTD 0.25, 4× actor cadence).
  - utd4_r4: utd4 with --num-rounds 4 (more rounds on the same data).
- v10 builder's final notes: v_s was computed over all 10 pathwise draws (grad_chunk = 1 in this config), and w was renormalized to mean 1 because indexed rows share the trunk. The early v10 loss is under this implementation. The leverage confound Neon identified applies regardless of normalization.
- utd4 (1725) at 2.0M: last-100 16,600 (median 16,753, flips 0.0%) vs 1712's 15,278, +1.3k. abs_td is 58% lower and c_cal 1.47 (best yet). Flips went 8.8% → 0.4% (transient). The pess_beta follow-up is on hold. Neon's predictions: ns256 2M 16.8–17.5k / 4M 17.9–18.8k; r4 2M 16.4–17.1k / 4M 17.4–18.2k.

## Direction reset (user critique, 2026-12-17)
The UTD, width and rounds arms are tuning, not uncertainty work. Their winner becomes the base, but the program returns to epistemic and aleatoric uncertainty. Key unexploited finding: ensemble disagreement doesn't measure the error that matters. More than 90% of the gain error is shared across heads (shared target; k16 is a no-op), and the dominant error is a systematic slope curse (A_new/A_old ≈ 0.6) that head spread can't see; pess_beta never activated.
Plan:
(1) Make the ensemble a posterior: per-head independent targets plus bootstrap masks, with the posterior scale calibrated online against the realized-vs-predicted gain we measure every rollout.
(2) Bayes-optimal actor step: treat the posterior covariance of ∇_a Q as additional curvature per action direction (not per state; that is what killed v10/SOCP).
(3) Thompson exploration via the indexed actor on the calibrated posterior.
(4) Aleatoric: a distributional head used only to separate noise from epistemic signal and to target tail flips. Low expected value on deterministic HalfCheetah, higher on Hopper and Walker.
- Neon §15: ranked builds on base_utd. v11_rlsvi: M=4 paired-twin self-bootstrapped posterior draws with Bayesian-bootstrap masks and zero-sum priors, discrete z vertices, and a decoupled unconstrained IndexHead (in v7, π_z moved 0.017 < std, i.e. sub-noise). Then v12_eb_dir: leverage-invariant per-state directional EB in Fisher-whitened action coordinates; a global λΣ_g would repeat the leverage confound. Then v13_jump (an escape from the local basin), and aleatoric work deferred to Hopper/Walker. v11 is being built. Gate at 2M: c_cal ∈ [0.6, 1.2], voi_bonus > 0, q_mean ≤ 1.10·ret/10, index_shift_over_std ∈ [1, 4]; kill if q_mean > 1.2·ret/10 or flips > 6% past 2M.
- Move to the NVIDIA desktop (RTX 5090): the working tree was rsynced to ~/Documents/repositories/cleanrl-qsd on nvidia-desktop. That box's own cleanrl checkout has a different HEAD and other WIP, so I left it untouched. The copy shares its .venv and runs/ by symlink, and the qsd_fast tfevents were copied over. Per the user, the AMD runs are not rerun, and slow configs (utd4 ~1.5k SPS) are not launched until they're optimized. v11 is code-only until then.
- Handoff: lead agent qsd-lead (cagents agent 05187d34, Claude Opus, auto mode) started on nvidia-desktop in cleanrl-qsd, with docs/HANDOFF-qsd-nvidia.md. Priority: speed, then v11_rlsvi.
- Check (AMD): utd4 (1725) last-100 is 17.03k at 3.37M (3M 16.64k), already above 1712's 8M final (16.85k). New best. r4 (1729) lost its early lead: 14.81k vs 14.98k at 1.25M, and it is slower, so I cancelled it. ns256 (1728) was cancelled externally at 0.34M ("by request"; autocull had marked it keep). Its 2M/4M predictions are untested.

## NVIDIA desktop (RTX 5090), lead session 2026-12-17
- Profile of v7 utd4 on the 5090 (job 43576, 180k steps, shared box), per 8192-step iteration: env_s 7–9 s, critic_s ~1.4 s, update_s 1.6–2.0 s (~780 SPS).
  - env: the C rollout runs 16 pure-spin-barrier threads but mlq grants 4 CPUs. RNG is per env, so the thread count is result-neutral; fix by matching threads to the granted CPUs.
  - critic: `_ens_update_priorities_kernel` is a single CTA at 373 µs/call, ~40% of per-update kernel time.
  - actor: the fp64 lgamma KL reductions are inductor kernels at ~25 ms/call, ~22 calls/iter (~0.6 s).
  - v7 tests on sm_120: the Triton kernels pass. Two pure-torch comparisons fail by TF32 tolerance only (1e-4).
- Red-team of v11 (independent subagent):
  - Units: α_t = a_t·kf_B has consistent units (Q per nat). But it double-counts the critic's own curvature, so π_m sits at ~½ the Thompson argmax.
  - Index shift: predicted index_shift_over_std is 0.3–0.7, so §15's [1,4] gate is unreachable. Note that v7's 0.59σ implies the per-state ∇_aQ spread is ~10–20× the mean slope.
  - Exploration tax: ≈ (1–4k)·s² return if all envs act on draws.
  - Adopted:
    - 4 z=0 control envs + 12 vertex envs (3/vertex);
    - LAP priority = mean_m w_im·max|td_m·| (max-over-8 with bootstrap weights pins rows with an untrained pair);
    - c_cal over pair means;
    - refresh cached a'_m after the index update;
    - log group returns, common vs differential index shift, std_m/std_0, per-pair MC calibration.
  - Red-team prediction vs utd4 at 2M: −0.6k to +0.2k.
- speed_v1 (`cleanrl/ppo_continuous_action_qsd_fast_ens_speed_v1.py`): default math = v7 (13 parity tests pass, job 43646). At utd4 on an idle 5090 with --cpus 8: env/critic/update = 0.044/0.205/0.171 s per 8192 steps, ~19k interval SPS vs v7's ~1.6k (job 43626). That is 11.5×, and an 8M run takes ~7 min.
  - Changes:
    - rollout threads = granted CPUs;
    - row-parallel LAP priority kernel (bitwise);
    - row-parallel fp64 Triton Beta-KL (1e-12);
    - fused fp32 readout;
    - graph-captured target refresh;
    - sm_120 kernel retune.
  - Opt-in math cuts measured but not defaulted: actor_gradient_passes 4 (−5.5%), cg_iterations 60 (−7%, direction cos 0.935).
- qsd_rlsvi_v1 (v11_rlsvi, `cleanrl/ppo_continuous_action_qsd_rlsvi_v1.py` + `shared/fast_fused_rollout_indexed_v3`) launched as job 43664 (utd4, seed 1, 8M). 15 tests pass (43663).
  - Builder found a compiled-backward NaN hazard: `amin` over twin pairs inside torch.compile gives a 0/0 gradient when recompute differs. Fixed with elementwise `torch.minimum`. Any compiled backward through amin/amax is suspect.
  - Pre-registered (lead + red-team), measured against 1725/speed_v1 utd4:
    - control-group return at 2M −0.6k…+0.2k;
    - index_shift_over_std 0.3–0.7 (diff 0.3–0.7, common 0.03–0.1);
    - std_ratio 0.7–0.9;
    - kf_B within +20% of utd4.
  - Falsifier/kill: vertex-mean return below control by >1k persistently past 1M with no control lift; td_rms > 15; q_mean > 1.15·ret/10; index_shift_over_std > 6; kf_B > 1.2× utd4 with no positive vertex−control.
  - The headline charts/episodic_return mixes 12 draw envs, so judge on episodic_return_control. Autocull protects qsd_rlsvi.
- RESULT qsd_rlsvi_v1 (43664, 8M): FALSIFIED.
  - Control-group return 13.71k @1.5–2M and 14.58k @7.5–8M vs speed_v1 utd4 15.24k / 16.30k, i.e. −1.5k at 2M, below the −0.6k floor.
  - Exploration prediction wrong: index_shift_over_std 0.004–0.019 (predicted 0.3–0.7), KL ~1e-3, std_ratio 1.000. Vertex returns equal control. The arm tested only the critic changes.
  - The critic broke: td_rms 8.5→15→20→46 (base 7→5→6→10), gain_err 2.18 vs 0.28, kf_A negative from ~3M, q_mean −270, voi_bonus ≈ 0.
  - Kill switch td_rms > 15 tripped at ~2M; not acted on because the whole run took 15 min.
  - Hypothesis: the unweighted td_ms counts rows that bootstrap weight w≈0 deliberately leaves unfit; prior_scale ∝ sqrt(td_ms) then grows → feedback. The §15.6 choice to "keep td_ms unweighted to avoid feedback" is likely backwards.
  - v2 ablations queued: no-boot / weighted td_ms / prior 0, plus an index-head optimization fix.
- speed_v1 utd4 (43660) final last-20 16.54k (7.5–8M mean 16.30k) vs AMD 1725 at 2M 16.58k / 3M 16.64k; 5090 2M 15.30k, 3M 15.94k.
  - Diagnostics match through 2M (td_rms lower on the 5090); after 3M kf_B is 7.5 vs 4.0 and eps is smaller.
  - Seed noise vs numerics unresolved: TF32 is on by default on NVIDIA (AMD gfx1201 effectively fp32). A/B job 43665: --torch-deterministic (TF32 off).
- TF32 A/B (43665, --torch-deterministic): 2M 14.93k, 8M 16.74k, vs TF32-on 15.30k / 16.54k. TF32 is not the cause of the 5090-vs-AMD 2M gap (16.58k). Engine check 43672 runs v7 itself on the 5090 to 3M.
- rlsvi_v2 (16 tests, 43673):
  - Changes:
    - one-hot vertices;
    - control envs interleaved {0,4,8,12};
    - headline = control return;
    - index head trained on a linearized deterministic tilt objective (96 Adam steps), which now moves 0.05–0.10σ.
  - α = max(a_t·max(kf_B,1), α_floor), with α_floor set so the optimum KL ≤ --index-kl-max 0.1. The floor binds every iteration, so the cap, not hindsight α, sets the exploration size (a picked constant; revisit).
  - Arms (8M, seed 1): 43674 default, 43675 --no-boot-weights, 43676 --td-ms-mode weighted, 43677 --prior-coef 0.
  - Predictions:
    - if prior feedback is the cause, tdw and prior0 keep td_rms_weighted ≤ ~10 and recover control return to within 0.5k of speed_v1; noboot also recovers.
    - if per-pair targets themselves are the cause, all four arms stay ≥1k down.
- Engine check (43672, v7 itself on the 5090, utd4): 1M 13.66k, 2M 14.45k, 3M 15.00k, 8M 15.43k, below speed_v1 (15.30k / 15.94k / 16.54k). The AMD gap (16.58k @2M) is hardware/seed, not speed_v1. speed_v1 stands as the 5090 reference.
- rlsvi_v2 arms (partial, 3–6M):
  - default (43674) control return tracks speed_v1 (5.5–6M 16.08k vs 16.38k; last-20 16.44k @6.3M);
  - noboot (43675) similar to 4M;
  - tdw (43676) behind (14.17k @2.5–3M);
  - prior0 (43677) hung with no output; cancelled.
  - td_rms still climbs without bootstrap weights (noboot 11→25→30), so bootstrap weighting is NOT the main driver; weighted td_ms only slows it. The v1 hypothesis is partly falsified.
  - BUT the arms do not test exploration: the index shift collapses to 0.000 after ~1M while its logged target stays ~0.13σ (a bug). Builder is debugging → v3.
  - kf_A stays healthy in v2 (unlike v1), so the critic blow-up in v1 had a second factor.
- FINAL rlsvi_v2 arms (control-group return 7.5–8M / last-20), vs speed_v1 utd4 16.30k / 16.54k:
  - default 16.11k / 16.21k;
  - noboot 15.79k / 15.66k;
  - tdw 14.82k / 14.39k.
  - The prior-feedback hypothesis is FALSIFIED: weighted td_ms is the worst arm (kf_B 41 vs 12, kf_A 4.3), and dropping bootstrap weights doesn't help either (kf_B 104 by 8M).
  - Default pair-RLSVI critic + boot ≈ base within noise (−0.2k) despite td_rms 53 (vs 10). The pair-RLSVI critic is roughly neutral on its own; any gain must come from exploration, which the stuck index head (shift 0.000 after 1M) never delivered.
  - Note: td_rms in pair mode is not comparable to the base (it includes the pair's prior structure and per-pair targets).
- v2 index-head collapse ROOT CAUSE (builder, instrumented job 43678): all ReLU units of the index head die.
  - Mechanism: Adam's sign-sized steps on x.weight times off-centre trunk features (|mean joint| ~0.7 over 512 dims) push pre-activations to −12…−15 < −|u|, an absorbing state with zero gradient.
  - Fix (v3): a non-affine LayerNorm before the even nonlinearity (NormIndexHead; still exactly 0 at z=0 and odd in z; C rollout v4 mirrors it). Real run: active units ~0.5, shift 0.08–0.14σ vs target 0.18σ, linearized gain positive.
  - Residual risk: slow unit death (16% by 1.6M).
- The prior0 "hang" was mlq host-memory throttling (newest job at the 2 GiB default charge; a v2/v3 run needs ~3.5 GiB). Always submit these with --memory 6G.
- TD decomposition (v3 diagnostics): stale cached targets under an old prior scale are <1% of TD (falsified); the prior-shaped residual is ~13% and growing. Most TD growth (4.5→16.5 by 1.6M) is elsewhere, most likely the per-pair self-bootstrap targets themselves.
- v3 arms launched: 43690 default (index_kl_max 0.1), 43691 --index-kl-max 0.3, 43692 --prior-coef 0. This is the first real exploration test.
  - Predictions vs speed_v1 (7.5–8M 16.30k): default −0.3k…+0.3k; kl03 −0.8k…+0.2k (more tax); prior0 ≈ default (prior adds little in-distribution).
  - Positive signal for the mechanism requires vertex_mean ≥ control and control ≥ speed_v1 at 4–8M.
- FINAL rlsvi_v3 arms. Control return 7.5–8M (vertex-mean) [last-20], vs speed_v1 16.30k [16.54k]:
  - default 15.94k (15.77k) [16.01k];
  - kl03 16.41k (16.33k) [16.07k];
  - prior0 15.55k (15.53k) [14.97k].
  - Exploration still tiny: achieved index shift 0.02–0.07σ against a target of 0.10–0.30σ (~30% tracking); active units ~0.4.
  - voi_bonus ≈ 0 (±0.05, sign-random) in every arm and window; the §15 gate (voi_bonus > 0) FAILS.
  - Critic quality is worse than base in every v11 variant: gain_err_rms_centered 1.6–2.3 vs 0.28; td_rms 25–37 vs 10; Q under-predicts MC return by 25–35 on all groups.
  - Verdict: v11_rlsvi (v1–v3) is FALSIFIED as a score improvement on HalfCheetah seed 1. Best arm (kl03) is +0.1k on the window and −0.5k on last-20, i.e. noise. Per the plan, v12_eb_dir is NOT built (gated on v11 benefit).
  - Interpretation: π_0's own action noise (1σ) dwarfs the posterior-driven displacement (≤0.07σ). With a KL/curvature-calibrated tilt, posterior draws can't move far enough to explore without paying the (1–4k)·s² tax, and the measured VoI of the moves made is zero.

## Weight-std / belief program on qsd_fast_ens_speed_v1 (HalfCheetah, seed 1, 8M steps)

Returns are means over the 150k steps before each mark. Four runs of the unchanged algorithm (43660, 45069, 45070, 45072) share a seed and
end at 15.9k-17.0k, so a single run needs more than about 17k at 8M to count as a gain.

| version | change | outcome |
|---|---|---|
| belief_critic v1-v3 | Kalman/Laplace belief is the critic's optimizer | v3 1.5k behind at 1M, cancelled |
| belief_eigen v4, v5 | critic Adam in the Kronecker eigenbasis | v4 crashed at 1.77M; v5 level with control to 2.5M |
| retrace_v7 (45113) | Retrace(0.9) critic targets | level at 1M; ratios cut the trace weight to 0.2-0.4; cancelled 1.5M |
| peng_v8 (45115) | Q^pi(lambda) without the cut (not Peng's) | diverged at 0.12M |
| peng_v9 (45120) | Peng's Q(0.9) | 8.0k vs 8.9k at 0.25M; cancelled |
| actor_states_v10 (45146) | actor step on 4 rollouts' states, fewer draws per state | 13.5k @1M, 14.9k @2M, 15.8k @4M, 16.1k @8M: no gain |

Simulator tests (`benchmarks/critic_truth_v1`), policy steps replayed in MuJoCo from saved states:
- State values are accurate (within ~4% after 0.5M). The control's full actor step is predicted to gain 5.6 in discounted return on its
  training states and really changes it by -2.6 +- 1.6 (21 checkpoints; median -0.1). v10: 4.5 predicted, 1.6 +- 1.6 real (12 checkpoints).
- Much of the predicted gain is fitted to the training batch. From 2M on, fresh states of the same old policy keep 21% of it (control) and 37%
  (v10). v10's median fresh gain is 0.0086 per state against 0.0035, but the score did not move.
- From 2M on, 0 of 192 random head-layer perturbations (KL 0.1) beat the current policy by more than 2 standard errors; 109 were worse.
  The late policy looks locally optimal in the directions tested.
- An actor-direction probe (45069) found no direction split by past gradient agreement, but it scored gains on the training states.
