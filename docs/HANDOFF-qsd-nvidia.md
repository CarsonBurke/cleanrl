# Handoff: QSD program → NVIDIA desktop (2026-12-17)

You are taking over an ML research program from the session on marvin-amd-1, which is going to sleep. Work in **~/Documents/repositories/cleanrl-qsd** on nvidia-desktop. That directory is an rsync copy of the AMD working tree.

- `.venv` and `runs/` are symlinks into `~/Documents/repositories/cleanrl`.
- That other checkout has its own HEAD and someone else's work in progress. Don't edit it or run git operations in it.
- The GPU and mlq queue on this box are shared with other projects (for example `wheel_*` jobs). Be a good citizen.

Read `CLAUDE.md` (project rules) first and follow it. The key rules:

- All GPU work goes through `mlq`.
- Seed 1, HalfCheetah-v4, 8M steps.
- No smoke runs.
- Versioned files; never edit frozen versions.
- Keep autocull running over your runs.
- CUDA only.

## Goal and user directives (binding)

1. Maximize the HalfCheetah score through **principled epistemic/aleatoric uncertainty and deep exploration** on the Q-SALE/PPO base. The user explicitly called out the recent drift into tuning (UTD, width, rounds). Those are settings, not the brief.
2. **The trainer is far too slow and must be optimized.** Don't launch slow configurations; make them fast first. The best configuration (utd4) ran at about 1.5k SPS on AMD, with roughly 86% of wall time in the actor update (Fisher-CG natural step plus line search) and about 11% in the critic.
3. **Do not rerun runs that already ran on AMD.** Their tfevents are copied under `runs/` (`*qsd_fast*`) so you can score against them. The AMD jobs (1725 utd4, 1728 utd4_ns256, 1729 utd4_r4) were mid-run when the box slept; they may resume when it wakes.
4. Report only real results to the user.

## State of knowledge

The full log is in `docs/dg-qsale-program.md` (tail it) and `docs/dg-diagnosis-neon.md` (derivations §12–§15.6).

**Engine:** `cleanrl/ppo_continuous_action_qsd_fast_ens_v7.py` and `cleanrl/shared/fast_fused_rollout_indexed_v2.{c,py}`. Main pieces:

- fused C rollout
- Triton K=8 critic kernels (forward, backward, dW+Adam), which were tuned for AMD gfx1201 (64 KB LDS, wave32). **Re-check correctness and retune them for the RTX 5090 (sm_120).**
- SALE encoder and LAP buffer
- Beta actor with Fisher-CG natural step
- Kalman hindsight trust radius
- shared-target ensemble with zero-sum priors
- indexed actor, a per-episode z that weights the heads

**Results** (last-100 returns):

| Run | @1M | @2M | @4M | @8M |
|---|---|---|---|---|
| 1712 `qsd_fast_ens_v7_aw256` | 12.49k | 15.13k | 16.29k | 16.85k (7.5–8M mean 17.22k) |
| 1725 `..._aw256_utd4` | 14.59k | 16.60k | — | — |

utd4's flags are `--actor-width 256 --num-steps 512 --history-span 8 --history-decay 0.7071 --critic-updates-per-rollout 2048`. It is the **best config**.

1729 r4 (`--num-rounds 4` on utd4) led utd4 early: 10.70k vs 9.05k at 250k.

**Falsified or dead:**

- HL-Gauss critic (v8_hl)
- multi-step zsa (v8_ms4)
- contrast consistency (v9)
- per-state variance reweighting of the actor (v10_js, SOCP): it suffers a leverage confound
- γ=0.995
- K=16
- critic-only UTD (it stalls at 2M because the actor can't keep up)

**Key diagnosis:**

- The ensemble's disagreement does NOT measure the error that matters. Over 90% of the gain error is shared across heads, because of the shared target. The dominant error is a systematic slope curse: A_new/A_old ≈ 0.6, the realized vs predicted first-order gain after refit.
- The current "indexed Thompson" is not real Thompson sampling. The shared target means each head never backs up its own future uncertainty, so nothing deep or long-horizon is going on. The z-policy also moves sub-noise around the mean policy (index shift 0.017 < std).
- `pess_beta` was 0 all run.

## Next work, in priority order

1. **Speed.**
   - Profile the utd4 config on the 5090 with the existing scripts/benchmarks (CLAUDE.md lists them) or the trainer's `timing` logs.
   - Cut actor-update cost without changing the math: CG on mean rows only (§15), batched or fused Fisher products, CUDA graphs, fewer host syncs, retuned Triton.
   - Validate any changed version with parity tests against v7.
2. **v11_rlsvi** (§15 and §15.6 of `docs/dg-diagnosis-neon.md`). This is real posterior/deep exploration:
   - M=4 paired-twin posterior draws over the K=8 heads.
   - Self-bootstrapped double-Q targets per draw: y_m = r + γ·min(Q^targ_m1, Q^targ_m2)(s', a'_m), with a'_m ~ π(·|s', z_m).
   - Bootstrap weights 4·Dirichlet(1,1,1,1), applied only to the critic gradient and never inside td_ms.
   - LAP priority = max_k |td_k|.
   - Discrete z vertices, one per draw, 4 envs each.
   - A decoupled IndexHead (exactly 0 at z=0) trained by a KL-tilted objective, E[min Q_m] − α_t·KL(π_z ‖ sg π_0), with α_t = max(kf_B, 1)·a_t.
   - Fisher CG on mean rows only.
   - Gates and kill switches are in §15/§15.6:
     - 2M gate: c_cal in [0.6, 1.2], voi_bonus > 0, q_mean ≤ 1.10·ret/10, index_shift_over_std in [1, 4].
     - Kill early if td_rms > 15, q_mean > 1.15·ret/10, or index_shift_over_std > 6.

   A partial v11 may have been started on AMD. If `cleanrl/ppo_continuous_action_qsd_fast_ens_v11.py` exists here, review it before reusing it; otherwise build from v7. Base it on the utd4 config, and make it fast before launching.
3. After that, per §15:
   - v12_eb_dir: leverage-invariant per-state directional empirical Bayes in Fisher-whitened action coordinates. It applies only if v11 passes its gate.
   - v13_jump: a basin-escape proposal for the index head.
   - Aleatoric work is deferred to Hopper/Walker.

Use subagents to red-team derivations and code before launching. Append results, beliefs and falsified predictions to `docs/dg-qsale-program.md`.

## Appendix: actor-update cost audit (Neon, FastEnsActorV1 in fast_ens_v7.py)

update_s is about 86% of wall time: up to 480 CG iterations per rollout over 2·N0 rows, plus 10 full-batch pathwise passes. These are Neon's proposed cuts, ranked. They are claimed to preserve the math, but each must be validated: cos(d_fast, d_ref) > 0.97, and matched one-step g_real within ±3%.

1. **Mean-row-only CG** (decouple the IndexHead, §15). This is exactly 2.2× faster. Add stratified Fisher row subsampling at N_F = 2048: the directional error is about √(3/N_F) ≈ 3.8%, below the 10–14% cg_res already shown to be score-neutral. The line-search KL stays on the full validation batch, so step length is exact.
2. **Wasted distill CG.** In v7 around L1975–2025, with zs_smart_tau_start=False and a late τ of 0.125, every rollout spends 60 CG iterations each at τ = 1, 0.5 and 0.25, all of which fail: 180 wasted iterations. Pre-filter using the cheap current KL with switch_kl(τ) ≈ τ²·switch_kl(1), or restart at min(1, 2·last_τ) with one retry.
3. **actor_cg_iterations** always hits its cap of 120, because cg_tol = 1e-5 is unreachable in fp16. Cap it at 50–60 with cg_tol = 0.05; the earlier Krylov audit found cg_res ≤ 0.20 neutral or positive.
4. **actor_gradient_passes 10 → 4.** Pathwise Monte Carlo standard error is already below 1%.
5. Minor: kl_refinements 8 → 5 and validation_samples 8 → 4.

Claimed net effect: update_s falls 6–10×, leaving the critic as the main cost.

## Note on the v11 draft
`cleanrl/ppo_continuous_action_qsd_fast_ens_v11.py` is a PARTIAL, UNTESTED draft from AMD and will not run. It is v9 with the contrast-consistency code removed, plus two uncalled Triton kernels (a per-pair target + bootstrap-weight forward, and an all-head LAP priority) that predate §15.6. Not yet written: critic wiring, pair priors, the discrete-z rollout, IndexHead training, and tests. Reuse or discard it as you judge.
