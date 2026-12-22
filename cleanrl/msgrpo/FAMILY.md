# Multi-Span-Batch GRPO (`msgrpo`) — Research Plan & Family Log

## 1. Core Premise & Motivation

Standard on-policy RL (PPO / GRPO) discards the rollout batch after taking K clipped gradient steps on policy weights `theta`. Across iterations, the policy `pi(a | s; theta)` is memoryless except through slow, globally-averaged SGD drift in `theta`.

**Core hypothesis:** Equipping a continuous-control policy with a **persistent, inter-batch recurrent associative memory `S_b`** updated from prior batches' rollout outcomes `(obs, action, mu, log_sigma, action - mu, advantage, age)` allows the model to:
1. Be **more parameter-efficient and faster-adapting** (a compact fast-weight matrix `S_b` of shape `(H, d_v, d_k)` acts as a state-indexed local policy-improvement / residual memory updated in one shot per batch).
2. Be **more exploratory in targeted ways**, because `S_b` (and its ridge inverse covariance `P_b`) informs the actor of what was tried, what worked, and which state regions remain under-visited across recent batches.
3. Learn **multi-span credit** across a window of `M` batches via truncated BPTT through the inter-batch memory transition (`S_{b-M} -> ... -> S_b`).

We decouple this into two clean experimental axes, starting from the SepClip control (`cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py`, ~9,008 on `HalfCheetah-v4` at 8M steps):
- **Stage 1 (Control): Base Modern GRPO** — critic-free, full Monte Carlo returns, RIPO clip, Dr. GRPO scaling.
- **Stage 2 (Independent Variable): Inter-Batch Recurrence via Batch-Symmetric KDA** — added on top of Stage 1 **and** cross-checked directly on `sepclip_control` (PPO+GAE) so a weak critic-free baseline cannot mask or confound whether inter-batch memory genuinely beats SOTA.
- **Stage 3 (Extensions, conditional on Stage 2 diagnostics):** Sparse Latent Attention (Perceiver) batch context + `fla.ops.kda.chunk_kda`, `G = 16` per-env multi-stream meta-exploration credit, and H-Net dynamic chunking for event-driven tasks (`Hopper-v4`, `Walker2d-v4`).

---

## 2. Stage 1: Base Modern GRPO Control (`grpo_continuous_action_control_v1.py`)

Built on `sepclip_control`'s `ResidualMLP` (SiTU-GLU, unit-L2 normalized matrices via `normalize_matrices()`, Beta policy `alpha, beta = 1 + softplus(logits)`, `ResidualHostMirror`, `RolloutTransfer`, `PhaseTimer`, `torch.compile`). Critic and GAE are completely removed.

### 2.1 Episode-Aligned Full Monte Carlo Rollouts
Without a critic, rollout boundaries cannot be bootstrapped:
- **HalfCheetah-v4 (`horizon = 1000`):** Synchronous episode-aligned rollouts with `num_envs = 16`, `num_steps = 1000` -> **16 complete episodes = 16,000 transitions per batch** (0% wasted transitions, 500 batches in 8M steps). Because `num_steps == horizon`, every batch covers all episode ages `[0, 999]` uniformly.
- **Warmup & Batch-End Obs Normalization:** Run 1 stochastic warmup rollout (`16,000` steps, charged to budget) to warm up `PooledObsNorm` before batch 1. Thereafter, snapshot `(mean, std)` once per batch so all 16 envs and all 1,000 steps share one consistent physical coordinate frame during rollout and update.
- **Hopper-v4 / Walker2d-v4 (`T_e <= 1000`, early termination):** Reset all 16 envs at batch start (`t = 0`), collect `num_steps = 1000`, and train strictly on completed episodes (masking only short trailing fragments after the last episode reset; any episode surviving to `t = 1000` truncates cleanly and is complete).

### 2.2 Returns & Advantage Estimation (RLOO + Dr. GRPO)
- Compute exact full Monte Carlo discounted reward-to-go from **raw rewards** (no `VectorRewardNorm` drift mid-episode):
  `G_{e,t} = sum_{k=t}^{T_e - 1} gamma^(k - t) * r_{e,k}`
- **Ablation arms on `gamma`:**
  - `gamma = 1.0` (`lambda = 1.0`, pure undiscounted full Monte Carlo — explicit control/ablation arm)
  - `gamma = 0.99` (matches `sepclip_control`'s return horizon)
  - `gamma = 0.97` (variance-reduction ablation: cuts MC variance as `~(1/(1-gamma))^3` and shrinks the `t = 999` missing-bootstrap shadow from ~150 steps to ~35 steps).
- **Unbiased Time-Aligned Leave-One-Out (RLOO) Baseline:**
  At episode age `t`, all active episodes share the same remaining horizon:
  `b_{e,t} = (1 / (N_t - 1)) * sum_{e' != e} G_{e',t}`
  `A_{e,t} = G_{e,t} - b_{e,t}`
  For variable-length envs (`Hopper`, `Walker2d`), if `N_t < 4` at extreme ages, fall back to a windowed/high-age alive-episode mean rather than `0/0` NaN or zeroing out record-breaking episodes.
- **Dr. GRPO Global Scaling:** Scale `A_{e,t}` by a single global batch std `batch_std + 1e-8` (not per-timestep std, not lagging EMA std). No reference-policy KL penalty (`kl_coef = 0.0`).

### 2.3 Capped Asymmetric RIPO Clip (Beta Policy)
Using `cleanrl/shared/fisher_leverage.py` (`beta_fisher_leverage`, `E[L(x)] = 2 * act_dim`):
- Pure symmetric RIPO accelerates entropy collapse by widening `A < 0` tail suppression, and uncapped upper RIPO can reach `r_upper = 4x-8x+` on routine 4.5-5 sigma Beta draws (`L ~ 360-830`), letting noisy positive MC outliers hijack `max_grad_norm = 0.5`.
- **Default (`ripo_upper`):**
  - `delta_high = isometric_rms^2 / (2 * act_dim)` (dimension-invariant across HalfCheetah=6, Walker2d=6, Hopper=3; default `isometric_rms = 0.3`)
  - `log_r_upper = min(sqrt(delta_high * L(x)), log(r_max))` (default `r_max = 1.6`)
  - Fixed lower bound `r >= 1 - clip_coef` (`0.8`) for lowering density.
- Also supports `--clip-mode asymclip` (`[0.8, 1.28]`) and `--clip-mode ripo_sym` as clean ablations, plus `--update-epochs` (`4` vs `10`).

---

## 3. Stage 2: Inter-Batch Recurrence via Batch-Symmetric KDA (`msgrpo_continuous_action_symkda_v1.py`)

### 3.1 Exploiting Data Symmetry: Why Batch-Symmetric KDA Beats Sequential 16k GDN/KDA
1. **Cross-environment permutation symmetry:** All 16 environments in Batch `b-1` were sampled in parallel from `pi_{b-1}`. Running sequential 16k-token GDN/KDA imposes an arbitrary env order where Env 0 decays away before Env 15 finishes.
2. **Gait-phase resolution vs coarse patching:** HalfCheetah (`dt = 0.05s`) completes a full stride in ~6-10 steps. Coarse 8-16 step patch keys smear across a whole stride, breaking single-step query matching during rollout.

### 3.2 Exact Batch-Symmetric KDA (Anchored Ridge Delta Rule)
The rank-1 delta rule `S_new = S_bar (I - beta k k^T) + beta v k^T` is 1 GD step on `0.5 ||S k - v||^2`.
Its **exact permutation-symmetric rank-L generalization** over all `L = 16,000` transitions minimizes:
`0.5 * sum_{i=1}^L w_i || S k_i - v_i ||^2 + 0.5 * lambda_b || S - S_bar ||_F^2`

Per head `h = 1..H` (`S_b in R^{H x d_v x d_k}`, default `H = 4, d_k = 32, d_v = 32`):
1. **Channel-wise KDA forget gate & prior precision** from batch summary `c_b`:
   - `a_b = sigmoid(W_a(c_b) + b_a)` in `(0, 1)^{H x d_k}` (init `b_a = +1.5`, ~0.82 retention)
   - `lambda_b = softplus(W_lam(c_b) + b_lam) + 0.01` in `R_+^H` (firm floor `1e-2` keeps Cholesky backward conditioned)
   - `S_bar = S_{b-1} * a_b[:, None, :]`
2. **Spectrally-normalized salience weights** (prevents `beta / L` spectral collapse):
   - `w_{h,i} = d_k * beta_{h,i} / (sum_j beta_{h,j} + tau)` (`tau = 1e-2`)
   - Guarantees `tr(G_{b,h}) ~ d_k` and `eig_avg(G_{b,h}) ~ 1.0` matching `lambda_b ~ O(1)` regardless of `L` or `beta` sparsity.
3. **Closed-form Batch-Symmetric Delta Update (FP32/FP64):**
   - `G_b = einsum('hlk,hl,hlj->hkj', K, w, K)` (`(H, d_k, d_k)`)
   - `M_b = einsum('hlv,hl,hlk->hvk', V, w, K)` (`(H, d_v, d_k)`)
   - `S_b = (lambda_b * S_bar + M_b) @ (lambda_b * I + G_b)^{-1}` via `torch.linalg.cholesky` + `cholesky_solve`.
   - Reduces algebraically to exact Gated DeltaNet / KDA for `L = 1` (by Sherman-Morrison), is 100% permutation-invariant across envs, has transition eigenvalues strictly in `(0, 1]` (no oscillation/explosion), and runs in **< 0.1 ms on RTX 5090** at full 16k-step resolution.

### 3.3 Encoder, Nonlinear Keys, Epistemic Uncertainty `u_b(s)`, and Actor Injection
- **Per-step writer input (`d_step = 43` on HalfCheetah):** `(obs, a_native, mu_beta, log_sigma_beta, a_native - mu_beta, A_norm, age_norm)` -> Input `LayerNorm` -> `Linear(d_step, 128) -> SiLU -> DepthwiseConv1D(k=5, padding=2, episode-masked) -> LayerNorm -> SiLU` -> `u_{e,t}`.
  - Projects `u_{e,t}` -> values `V` (LayerNorm'd) and salience `beta = softplus(W_beta(u_{e,t}))`.
- **Nonlinear state-addressed keys/queries:** `phi_k(obs)` and `phi_q(obs)` are 2-layer MLPs (`obs_dim -> 64 (SiLU) -> H * d_k`, L2-normalized per head), avoiding the `rank <= obs_dim = 17` linear bottleneck.
- **Free inter-batch epistemic uncertainty `u_b(s)`:**
  Maintain decayed key precision `C_b = Diag(a_b) * C_{b-1} + G_b`, precompute `P_b = (lambda_b * I + C_b)^{-1}` (`(H, d_k, d_k)`).
  During rollout and update, compute per-head quadratic form:
  `u_b(s) = einsum('bhk,hkj,bhj->bh', q, P_b, q)` -> `log(u_b(s) + 1e-4)` concatenated with `m_raw = einsum('hvk,bhk->bhv', S_b, q)`.
  Gives exact GP-UCB novelty/uncertainty awareness from Batch 2 with zero extra networks.
- **Structurally-anchored values (ablation arm):** Anchor the first `act_dim` channels of `V` (or an additive residual) to `tanh((a_native - mu_beta) * A_norm)` so `S_b @ phi_q(s)` provides immediate state-local policy-improvement momentum from Batch 2, bypassing the 500-batch cold-start bottleneck.
- **Optional out-of-sample auxiliary supervision (`--aux-coef`):** Predict Batch `b`'s advantage-weighted action shift `(a_native - mu_beta) * A_norm` from `S_b @ phi_q(s_b)` (16,000 dense supervised targets/batch, strictly out-of-sample across batches).
- **Hypersphere-safe `ResidualMLP` injection & CPU Host Mirror:**
  - `m_dir = F.normalize(mem_proj(cat([m_raw, log_u])), p=2, dim=-1)`
  - `h = F.normalize(self.first(obs), p=2, dim=-1)`
  - `h_in = F.normalize(h + tanh(mem_gate) * m_dir, p=2, dim=-1)` (with `mem_gate` initialized at `0.0`: exact identity on Batch 1, non-zero gradient to `mem_gate` on Batch 2, activating `theta_write` immediately)
  - `branch = F.normalize(self.second(8.0 * h_in), p=2, dim=-1)`
  - `logits = self.readout_gain * self.head(8.0 * F.normalize(h_in + branch, p=2, dim=-1))`
  - Fully mirrored in FP32 NumPy/C inside `MemoryResidualHostMirror` (`S_b` and `P_b` copied once per iteration alongside `refresh()`).

### 3.4 Multi-Span BPTT (`M = 4` Batches) & Credit Assignment
- **Raw-obs GPU ring buffer (`M = 4`, ~11 MB VRAM):** Store raw `obs` + `(a_native, mu, log_sigma, A_norm, age_norm, valid_mask)` and normalize all `M` spans on GPU with the frozen `obs_norm_snap` of Batch `b`.
- **Exact epoch-0 parity (`ratio == 1.0000`):** Before rollout `b`, unroll `S_{b-M}^{anchor} -> ... -> S_b^{rollout}` under `no_grad` with current `theta_write`. During update `b`, unroll the exact same `M`-step span from the same detached anchor with autograd enabled. After update `b`, advance the anchor by 1 step with updated `theta_write`.
- **Decoupled writer cadence (`--writer-epochs 2`):** Update `theta_write` via BPTT on the first 2 epochs of each batch, then freeze `S_b` (recomputed once with updated `theta_write`) for the remaining actor epochs — preventing 10-epoch noise memorization and cutting writer BPTT compute by 5x.
- **Separate gradient clipping (`sepclip`):** Clip `actor_parameters` and `memory_parameters` separately to `max_grad_norm = 0.5`.

---

## 4. Stage 3: Conditional Extensions

1. **Stage 3a — Sparse Latent Attention (Perceiver) Batch Context + KDA:** Patchify `Batch_{b-1}` (`P = 4` -> `4,000` patches), cross-attend with `M_lat = 64` latents + 1 self-attention block to synthesize cross-episode comparisons, driving dynamic KDA gates `(a_b, lambda_b)` and/or updating a global state via `fla.ops.kda.chunk_kda`.
2. **Stage 3b — Multi-Stream Meta-Exploration (`G = 16` independent 1-env streams, `K = 2` frozen-`theta` batch spans):** Only if epistemic uncertainty `u_b(s)` alone is insufficient to drive inter-batch exploration. (`G = 16` gives 15 LOO baselines and direct 1-episode-to-next-episode credit, strictly dominating `G = 4`.)
3. **Stage 3c — H-Net Dynamic Chunking:** For `Hopper-v4` / `Walker2d-v4` if event-driven boundaries (impacts/stumbles) bottleneck fixed local context.

---

## 5. Diagnostics & Run Log

### Key TensorBoard Metrics
- Policy / GRPO: `charts/episodic_return`, `losses/policy_loss`, `losses/entropy`, `losses/approx_kl`, `losses/clipfrac`, `grad/actor_preclip_norm`, `timing/*_s`
- Memory / Credit: `mem/ablation_kl` (`KL(pi(.|S_b) || pi(.|0))`), `mem/inter_batch_kl` (`KL(pi(.|S_{b+1}) || pi(.|S_b))`), `mem/state_norm`, `mem/mem_gate`, `mem/forget_gate_mean`, `mem/forget_gate_std`, `mem/lambda_mean`, `mem/beta_adv_corr`, `mem/beta_abs_adv_corr`, `mem/u_mean`, `mem/u_entropy_corr`, `grad/memory_preclip_norm`.

### Experiment Queue & Results Log (HalfCheetah-v4, 8M steps, seed=1)

| Run Name | Script / Config | MLQ Job | 1M | 2M | 4M | 8M (Final) | Notes |
|---|---|---|---|---|---|---|---|
| `sepclip_control_rerun_1110` | PPO+GAE reference | ref | 2430 | 4610 | 6830 | ~9008 | Baseline PPO control |
| `msgrpo_ctrl_g099_v1` | Stage 1 GRPO, `gamma=0.99`, capped RIPO `r_max=1.6`, `epochs=10` | 23266 | 1114 | 2097 | 2447 | 4354 | Primary Stage 1 control (still climbing at 8M; high MC grad noise) |
| `msgrpo_ctrl_g100_v1` | Stage 1 GRPO, `gamma=1.0` (full undiscounted MC), capped RIPO | 23267 | 109 | 346 | 680 | 1393 | User-requested `gamma=1` arm (`mc/return_std ~ 453`, high KL `0.06-0.075`) |
| `msgrpo_ctrl_g097_ep4_v1` | Stage 1 GRPO, `gamma=0.97`, `epochs=4`, capped RIPO | 23268 | 1042 | 1436 | 2660 | 2397 | Fastest to 500k/4M, then stalled from under-updating (`epochs=4`, `kl -> 0.005`) |
| `msgrpo_symkda_pure_v1` | Stage 2 SymKDA on GRPO (pure learned `V`, `M=4`, `u_b(s)`) | 23269 | 792 | 1713 | 2501 | 4062 | Caught `ctrl_g099` at 4M-6M (3401 vs 3418), then lost 300 pts at 6M-8M as `inter_batch_kl` spiked to `0.045-0.107`; `ablation_kl=2.95` vs `inter_batch_kl=0.001-0.006` at 1M-4M shows `S_b` acted mostly as a static extra MLP branch |
| `msgrpo_symkda_anch_v1` | Stage 2 SymKDA on GRPO (anchored `V` + `u_b(s)` + aux `0.1`) | 23270 | 813 | 1749 | 2652 | 3664 | Beat `ctrl_g099` at 4M (2652 vs 2447), then lagged late (`ablation_kl=2.86`, `inter_batch_kl=0.008`) |
| `sepclip_symkda_v1` | Stage 2 SymKDA on `sepclip_control` (PPO+GAE cross-check) | 23271 | 2813 | 4368 | 5966 | 7853 | Led `sepclip_pooled_norm_v2_both` early (`1151 vs 626` @500k, `2813 vs 2202` @1M), then trailed late (`7853 vs 8739`); confirmed v1 static-MLP + late noise signature under clean GAE too |
| `msgrpo_symkda_v2_pure` | v2 Outcome-Only `V` (`no obs/mu`, `bias=False`, soft radial norm, `no u`) on GRPO | 23472 (replaces hung 23463) | 1188 | 2260 | 3152 | **4585** | Highest AUC (`2869`), beat `ctrl_g099` at every checkpoint (`+705 @4M`, `+525 @6M`, `+231 @8M`); `inter_batch_kl=0.0024`, `ablation_kl=1.09` |
| `msgrpo_symkda_v2_anch` | v2 Outcome-Only `V` + anchored `[grad_mu, grad_var]` on GRPO | 23464 | 999 | 1788 | 3023 | **4717** (max 5240) | **#1 final**: +363 pts over `ctrl_g099` (4354), +1053 pts over `v1_anch` (3664); `inter_batch_kl=0.0032` (30x calmer than v1); note `ablation_kl=5.75` warrants odd-activation/centered-`V` check for residual `silu` DC leakage |
| `sepclip_symkda_v2_pure` | v2 Outcome-Only `V` (`no u`) on `sepclip_control` PPO+GAE | 23465 (cancelled) | — | — | — | cancelled | Dropped to focus compute strictly on `msgrpo` |
| `sepclip_symkda_v2_anch` | v2 Outcome-Only `V` + anchored `[grad_mu, grad_var]` on PPO+GAE | 23466 (cancelled) | — | — | — | cancelled | Dropped to focus compute strictly on `msgrpo` |
| `msgrpo_ctrl_wide_v1` | Matched static-capacity control (`static_q -> static_S -> mem_proj`, no recurrence, `fast_ops`) | 23482 | 957 | 2147 | 3223 | **4530** (±276) | Confirmed 64-wide extra capacity was worth +176 pts over `ctrl_g099` (4354); ran at `50k overall / 61k interval SPS` |
| `msgrpo_symkda_v3_strict` | v3 Strict zero-DC (`odd tanh` + batch-centered `V`, `E[V]==0`, `fast_ops`) | 23483 | 916 | 1789 | 3487 | **4861** (±43) | **Beat `ctrl_wide_v1` by +331 pts** with `E[V]==0` strictly; sealing `silu` DC woke up salience (`beta_abs_adv_corr=+0.28`, `beta_adv_corr=-0.26`)! |
| `msgrpo_symkda_v3_xbatch_rloo` | v3 Cross-batch `(S_R, S_mu)` progress+policy-delta + direct logit `S_pi` (RLOO adv) | 23484 | **1256** | **2781** | 3348 | **5532** (±39) | **#1 OVERALL (+1,178 over `ctrl_g099`, +1,001 over `ctrl_wide_v1`, `Avg all=3,314`)!** `sr/ev_prev=0.752`, `beta_dr_corr=+0.31`, `entropy=-4.56`; note unbounded logit readout let `state_norm->276` & `forget->0.955` drive spiky mid-jump transitions (`inter_batch_kl=0.02-0.05`) |
| `msgrpo_symkda_v3_xbatch_srbase` | v3 Full coupled critic-free KDA `(S_R, S_mu, S_pi)` + unbiased LOO `S_R` baseline | 23492 (relaunch of 23485) | 1253 | 2102 | 2988 | **3723** (±63) | Frozen 128-D RFF `EV=0.45-0.54` + replacing exact time-step RLOO + stale prior shift (`xbatch_progress=+2.4..+5.6`) stalled entropy at `+0.30` |
| `msgrpo_ctrl_nonorm_w64_v2` | Fast Stage 1 control, `--no-norm-adv` (`BatchSnapshotRewardNorm`), `width=64` | 23488 | 884 | 1721 | 3339 | **4328** (±100) | Much faster mid-run (`+892 @4M`, `+608 @6M`, `Avg all=2,853 vs 2,572`), `64k overall / 70k interval SPS`! |
| `msgrpo_ctrl_nonorm_w128_v2` | Fast Stage 1 control, `--no-norm-adv`, `width=128` | 23489 | 960 | 1892 | 2203 | **3779** (±411) | `lr=0.0024` too hot for `width=128` (`Avg all=2,269`) |
| `msgrpo_symkda_v4_clean_w128` | v4 Zero-confound: `--no-norm-adv`, `width=128`, shared-trunk query `q=W_q(h.detach())`, direct logit `S_pi` + LOO `S_R` | 23490 | 1107 | 1716 | 2163 | **2588** (±36) | `width=128` `lr=0.0024` drove `approx_kl=0.123`, `clipfrac=0.30-0.41`, `entropy=+0.16`, dead salience (`beta_dr_corr=0.03`) |
| `msgrpo_ctrl_wide_logit_v1` | Track 1a: Exact static direct-logit control matching `v3_xbatch_rloo` (unbounded `static_S -> logits`, no `soft_l2_squash`) | 23525 | — | — | — | failed @32k | Dynamo graph break on `kl_divergence` inside `graph_compile(rollout_statistics)` (trivial 2-line fix to move outside compile) |
| `msgrpo_symkda_v3_xbatch_lam025` | Track 1b: `v3_xbatch_rloo` with `--lambda-floor 0.25` ONLY (isolates KDA nullspace blowup without logit-squash confound) | 23526 | 1145 | 2605 | 3829 | **4880** (±466) | Higher AUC than `v3_xbatch_rloo` (`3,379 vs 3,314`, `+481 @4M`, `entropy=-4.76`), halved `state_norm` (`151 vs 276`) & `read_norm` (`58 vs 101`) |
| `msgrpo_kda_rloo_v1` | Fork 2A: Pure MC GRPO + Deep-Kernel FWL-centered residualized KDA `S_V` (strictly causal `phi_theta`, float64 LOO) | 23527 | 846 | 1864 | 3619 | **4810** (±374) | FWL fixed `srbase` completely (`kda/ev_resid=0.896`, `kda/ev_total=0.926`, `+1,087` vs `srbase`), proving remaining 4.8k->8.6k gap is pure MC tail variance, not `V(s)` accuracy! |
| `msgrpo_kda_lstd_v1` | Fork 2B: Deep-Kernel Batch-Symmetric KDA-LSTD(lambda) + Fast-Weight GAE (`PooledObsNorm`+`PooledRewardNorm`, zero SGD critic) | 23528 | **3471** | **5041** | **6956** | **8602** (±82) | **2.8x faster @500k (1847 vs 669), +1041 @1M, AUC 6,172 > both PPO baselines (6,062/6,089)!** `EV=+0.433` on iter 1 (`-6.0` for PPO), `0.937 @4M`, steady `71.7k SPS` |
| `msgrpo_kda_lstd_ucb_v1` | Fork 2C: `msgrpo_kda_lstd_v1` + `--epistemic-coef 0.05` post-action elliptical novelty `u_b(s_{t+1})` + free LOO `V_int` | 23529 | **3736** | **5320** | **7043** | **8755** (±65) | **#1 OVERALL! Beat `sepclip_pooled` (8,693) at 8M AND beat BOTH PPO baselines in AUC (6,307 vs 6,062/6,089)!** Lifted EVERY checkpoint (`+265 @1M, +279 @2M, +153 @8M`), `EV=0.987 @6M`, `63.7k overall SPS` (~2.1 min!) |
| `msgrpo_kda_q_lin_unbiased_v1` | Fork 2B Q(s,a): Linear `g(s)` (`q_quad_dim=0`), exact unbiased Q-Prop (`q_blend_beta=0.0`), `q_gae_lambda=0.80`, `c_tr=0.20`, on `kda_lstd_ucb_v1` base | 23553 | **3649** | 4973 | 6823 | **8948** (±114) | **NEW #1 OVERALL (+193 over `kda_lstd_ucb_v1`, +255 over `sepclip_pooled`, AUC `6,337` vs `sepclip_control` `6,062`, @500k `1,965`)!** Zero bias; `q/r2_ext ~ 0.0015` shows tiny true `Q-V` signal |
| `msgrpo_kda_q_lin_soft_v1` | Fork 2B Q(s,a): Linear `g(s)` (`q_quad_dim=0`), Soft-Q-Prop (`q_blend_beta=0.35`, gated by `eta_loo`), `q_gae_lambda=0.80`, `c_tr=0.20` | 23554 | 3582 | 4791 | 6152 | **7860** (±459) | **Regression bug diagnosed:** gated `beta_eff = 0.35 * eta_loo` (`eta = Cov/Var ~ 0.80`, NOT `R^2 = 0.0015`!) -> blindly threw away ~28% of real `A_GAE_ext` (`res_adv_std` dropped 32%) |
| `msgrpo_kda_q_quad_soft_v1` | Fork 2B Q(s,a): Quadratic `(g(s), h(s))` (`q_quad_dim=12`), Soft-Q-Prop (`q_blend_beta=0.35`), concave Newton brake + asymmetric ridge `lam_g=0.05, lam_h=0.20` | 23555 | 3574 | 4754 | 6132 | **7511** (±691) | Same `eta_loo` vs `R^2` gating bug (-30% `A_GAE_ext`) PLUS `h_neg_frac=0.94-0.99` over-compressed entropy (`-4.63`) |
| `msgrpo_kda_lstd256_ucb_v1` | Fork 2B-TD0 Arm 1 control (`msgrpo_kda_td0q_v1.py`): upgraded `V_LSTD(D=256, H=256, phi_steps=6)` + `u_b(s')` (`epistemic_coef=0.05`), `--w-path-max 0.0` | 23678 | 3391 | 4558 | 5915 | **8206** (±90) | **Regression (-549 vs `D=128` `8755`, 3x slower `21.0k SPS`):** `EV=0.985` was denominator inflation from noisier gait (`ext_adv_std` +38% worse); `q_phi_steps` still ran passively (`phi_update_s` 8x slower) |
| `msgrpo_kda_td0q_hybrid_v1` | Fork 2B-TD0 Arm 2 (`msgrpo_kda_td0q_v1.py`): Nonlinear Dueling TD(0) `Q` + pathwise `dQ/da` (`w_path_max=0.35`, `q_c_lcb=1.0`, `kl_wall_coef=500`) | 23679 | 2908 | 4348 | 5424 | **6962** (±57) | **Killed by `kl_wall` + underfit Cholesky Q:** `kl_wall` blew `grad/actor` 19x (`1.32`), cut `approx_kl` 2.5x (`0.0078`) & `clipfrac` 3x (`0.05`); Q only hit `r2_act=0.04-0.10`, **BUT** `corr_vs_gae / (0.34*sqrt(r2_act)) = 95-100%` proved `V_LSTD` TD(0) target has ~100% signal purity! |
| `msgrpo_kda_td0q_strong_v1` | Fork 2B-TD0 Arm 3 (`msgrpo_kda_td0q_v1.py`): Stronger pathwise TD(0) `dQ/da` (`w_path_max=1.0`, `q_c_lcb=1.0`, `kl_wall_coef=500`) | 23680 | 2153 | 3575 | 4938 | **6681** (±73) | 3x stronger `kl_wall` choke (`approx_kl=0.0065`, `clipfrac=0.042`, `@500k=738`); `q/purity ~ 100%` confirmed again |
| `msgrpo_kda_lstdq_mix_cv_v1` | Fork 2D (`msgrpo_kda_lstdq_v1.py`): Batch-History Dueling Expected-SARSA Mixed-Trace `LSTDQ` (`D_s=128, D_a=96`, `trace_k0=0.95`, 32-step scalar-head Option (ii) basis) + Exact Unbiased All-Actions CV-PPO (`K=8` RLOO) | 23802 | 3229 | 4228 | 5751 | **7891** (±48) | **Scalar-head rank collapse + MemoryHigh thrash (4.1k SPS):** `eff_rank_a` collapsed `29 -> 2.0`, `min_sv_A` crashed 100x (`0.00007`), `phi_loss` spiked to `8.0 @1M`; `r2_td0_act` decayed `0.097 -> 0.002` |
| `msgrpo_kda_lstdq_mix_aa_v1` | Fork 2D (`msgrpo_kda_lstdq_v1.py`): Mixed-Trace `LSTDQ` (`trace_k0=0.95`) + Pure All-Actions Q-PPO (zero `A_GAE` in actor) | 23803 | 2046 | 2121 | 1918 | **2157** (±315) | **Rank-1.3 collapse + `e_V` noise wall:** `eff_rank_a -> 1.34`, `r2_td0_act = 0.005-0.06`, `aq_std = 0.002 < int_adv_std = 0.008` (29.4k SPS) |
| `msgrpo_kda_lstdq0_aa_v1` | Fork 2D (`msgrpo_kda_lstdq_v1.py`): Pure TD(0) `LSTDQ(0)` (`trace_k0=0.0`) + Pure All-Actions Q-PPO (zero `GAE`, zero traces) | 23804 | 29 | 359 | 1015 | **1425** (±91) | Same action rank collapse (`eff_rank_a -> 3.0`, `r2_td0_act = 0.01-0.05`); **NOTE:** pure TD(0) `LSTDQ(0)` STILL hit `q/ev_gae_ret = 0.983 @500k` & `0.970 @6M` with zero traces! |
| `msgrpo_kda_physq_cv_h1_v1` | Fork 2E (`msgrpo_kda_physq_v1.py`): Physics-Factored Batch-History TD(0) `Q_hat = r_hat + gamma V_LSTD(s + Delta_s_hat)` (`M_dyn=8`, eager twin `[256,256]`, GPU `obs_norm` renorm) + Exact Unbiased All-Actions CV-PPO (`q_alpha=0.0, H=1, K=8`) | 23944 | 3518 | 4734 | 6953 | **8695** (±38) | **Clean `48.0k SPS`, `2.0G` RAM (0 reclaims):** `dyn/r2_ds_oos=0.991`, `r2_r_oos=0.999`, **YET** `dyn/disagree_q=0.47-0.62` & `q/corr_aq_gae=0.036-0.107` (0.9% dyn error = 50% of narrow-`sigma_a` displacement!) |
| `msgrpo_kda_physq_blend_h1_v1` | Fork 2E (`msgrpo_kda_physq_v1.py`): Blended All-Actions `Q_hat`-PPO (`q_alpha=0.7, H=1, K=8`) | 23945 | 3668 | 4376 | — | culled @3.8M | **ALL-TIME RECORD `@500k = 2,294` (+420 over `lstd_ucb`, 3.4x over PPO!)** while `sigma_a` was wide (`disagree_q=0.37`), then collapsed at 3.8M (`327`) as `sigma_a` narrowed & `disagree_q` grew to `0.57` |
| `msgrpo_kda_physq_blend_h3_v1` | Fork 2E (`msgrpo_kda_physq_v1.py`): 3-step deterministic-`mu_b` lookahead `Q_hat^{(3)}` + Blended All-Actions PPO (`q_alpha=0.7, H=3, K=8`) | 23946 | 2918 | 4277 | — | culled @3.3M | 3-step compounding pushed `dyn/disagree_q` to `0.88-1.21` (100% dynamics noise share) |
| `msgrpo_kda_geppo_utd2_v1` | Fork 3 Arm 1 (`msgrpo_kda_geppo_v1.py`): Multi-Span-Batch V-Trace GePPO (`actor_span=3, decay=0.65, rho_bar_pg=1.5`, `epochs=6, rounds=1, target_kl=0.030, lr_floor=0.0`), Raw-LSTD (`--no-retrace-lstd`), `epistemic_coef=0.05` | 24025 | **3779** | **5822** | **7775** | **9382** (±418) | **ALL-TIME AUC RECORD `6,986.5` (+925 over PPO `6,062`, +679 over `lstd_ucb` `6,307`)!** Beat PPO 8M score by 6M (`8,935`), `ess_k3=0.83-0.96`; slowed 6M-8M only as `lr->0` dropped `kl->0.005` |
| `msgrpo_kda_geppo_retrace_utd2_v1` | Fork 3 Arm 2 (`msgrpo_kda_geppo_v1.py`): Same as Arm 1 + `--retrace-lstd` (Triton forward-scan Retrace-KDA-LSTD + V-trace `phi` targets) | 24026 | 3765 | 4943 | 6599 | **8175** (±731) | **Clean A/B proved `--retrace-lstd` hurt by `-1,208` pts (`-970` AUC):** `c_{t-1}=min(1,is)` shortened prior LSTD trace `16.7->3.3` steps, inflating `w_norm` (`2.69 vs 1.98`) & lowering `min_sv` (`0.0028 vs 0.0044`) & `EV` (`0.924 vs 0.949`) |
| `msgrpo_kda_geppo_reanchor_r2_v1` | Fork 3 Arm 3 (`msgrpo_kda_geppo_v1.py`): `--retrace-lstd`, 2-round re-anchored V-Trace GePPO (`epochs=4, rounds=2, target_kl=0.020, lr_floor=0.25`) | 24027 | **3784** | 4729 | **7379** | **9661** (±180) | **NEW #1 OVERALL `9,660.6` (+738 over PPO `8,923`) + ALL-TIME `@500k=3,138` (4.8x PPO!), EVEN WITH `-1,208` `--retrace-lstd` drag!** Epoch-end `target_kl` overshot (`r1+r2_kl=0.11` @2M), then surged `+1,376` in 6M-8M (`8,284->9,661`) at `1.8G` RAM / `54k SPS` |
| `msgrpo_kda_geppo_r2_raw_v1` | Fork 3 2x2 factorial (`msgrpo_kda_geppo_v1.py`): `--no-retrace-lstd`, 2-round re-anchored V-Trace GePPO (`epochs=4, rounds=2, target_kl=0.020, lr_floor=0.25`) | 24046 | **4766** | — | — | failed @1.34M | **SHATTERED EARLY RECORDS (`@500k=3,254`, `@1M=4,766` = +982 over `reanchor_r2`, +2,310 over PPO!),** then blew up `exp(logratio)` to NaN after unbraked epoch-end overshoot (`r2_kl=0.137`, `approx_kl=0.376`, `ent=-3.82` @1.34M) -> directly motivated v2 pre-step exact-KL brake + decoupled Beta-KL MD! |
| `msgrpo_kda_geppo_v2_fullgae_brake` | Fork 3 v2 Arm 1 (`msgrpo_kda_geppo_v2.py`): `--no-retrace-lstd`, Full-Horizon LOBO-GAE, Pre-Step Exact FP64 Beta-KL Brake (`target_kl=0.020, brake_mult=1.5`), PPO (`rounds=2, epochs=4, lr_floor=0.30, actor_span=3`) | 24098 | 3864 | 4702 | 6104 | **8146** (±624) | **Over-braked (89% brake trips -> `5.3` updates/iter @4M!):** analytical `kl_exact` is ~2.5x larger than `approx_kl` (`0.039` vs `0.014`), so `target_kl=0.020` on `kl_exact` starved UTD below vanilla PPO! |
| `msgrpo_kda_geppo_v2_decoupled_md` | Fork 3 v2 Arm 2 (`msgrpo_kda_geppo_v2.py`): Arm 1 + Smooth SPO (`clip=0.2, [-1.5,1.0]`) + Exact Decoupled Beta-KL Mirror Descent (`kl_mean_coef=0.15, kl_conc_coef=2.0`) | 24099 | 2860 | 4572 | 5668 | **7464** (±706) | **SPO+`kl_conc` choked `approx_kl` 4x (`0.003-0.006`, `clipfrac=0.03`)** + compiled `lgamma`/FP64 pushed RSS to `2.0G` (752k reclaims) |
| `msgrpo_kda_geppo_v2_decoupled_r3` | Fork 3 v2 Arm 3 (`msgrpo_kda_geppo_v2.py`): Arm 2 scaled to 3 rounds (`rounds=3, target_kl=0.018, lr_floor=0.35`), 5-batch pool (`actor_span=4, actor_decay=0.70, ess_gate_floor=0.70`), fresh `kda_span=4` | 24100 | 3165 | 4224 | — | culled @2.0M | Same SPO choke (`approx_kl=0.008`, `brake_trips=0.78`, `actual_updates->12.9`); **NOTE:** proved `ess_k4=0.81-0.93` even at 3 rounds! |
| `msgrpo_kda_geppo_v3_r2_vtrace` | Fork 3 v3 Arm 1 (`msgrpo_kda_geppo_v3.py`): Lean `1.8G` v1 PPO + clamped `logratio` + pre-step `approx_kl` brake (`2.0 * 0.020 = 0.040`), `--no-retrace-lstd`, `vtrace`, `r=2, ep=4, lr_floor=0.30, actor_span=3` | 24123 | **4386** | **5973** | **7723** | **10286** (±93) | Score-function PPO ceiling: **10,285.6** (`7,308` AUC, `44.7k SPS`, `1.9G` RAM, `@6M=9,379`), `+1,363` over `sepclip_control` (`8,923`), **BUT STILL -5,507 behind on-policy TD(0) Q + pathwise Fisher `q_sale_v46` (`15,793`)!** |
| `msgrpo_kda_geppo_v3_r2_fullgae` | Fork 3 v3 Arm 2 (`msgrpo_kda_geppo_v3.py`): Identical to `24123` + `--advantage-mode full_gae` | 24124 | 4377 | 5195 | 7196 | **8468** (±991) | Clean 1-axis A/B proved V-trace beat `full_gae` by `+1,818` pts (`10,286` vs `8,468`) |
| `msgrpo_kda_geppo_v3_r1_sustained` | Fork 3 v3 Arm 3 (`msgrpo_kda_geppo_v3.py`): `24025` (`9,382 / 6,987 AUC`) unchained through 6M-8M (`r=1, ep=8, target_kl=0.030, lr_floor=0.30, actor_span=4, decay=0.70`) | 24125 | 4175 | 5387 | 7608 | **10025** (±71) | Broke 10k cleanly (`10,025.2`, `6,973` AUC, `1.8G` RAM) |
| `msgrpo_kda_geppo_v3_r3_symclip` | Fork 3 v3 Arm 4 (`msgrpo_kda_geppo_v3.py`): 3 rounds (`r=3, ep=4, target_kl=0.018, lr=0.0018, lr_floor=0.35`), symmetric log-ratio `clip=[0.8, 1.25]`, `actor_span=4, ess_gate=0.70` | 24126 | 4448 | 5306 | 6696 | **8897** (±76) | 3 rounds over-rotated on stale `V^{pi_0}` |
