You are an independent ML-research critic and proposer. Repo: /home/marvin/Documents/repositories/cleanrl (read its CLAUDE.md first; the goal is maximizing PPO-family benchmark scores on HalfCheetah-v4 / Hopper-v4 / Walker2d-v4 via novel exploration and algorithmic ideas).

Do NOT edit any existing file, do NOT submit or launch training/benchmarks (no `mlq submit`, no direct python training). Reading files, reading TensorBoard runs via `scripts/score_runs.py` / `scripts/watch_run.py`, and `mlq status` are fine. Write your only output to `benchmarks/energy_sweep_v1/codex_critique.md`.

## Context

Paper: Hoover, Blayney, Whittington (2026), "Classical Energies Learn to Reason 1,000x Faster than Looped Models" (CRAM), arXiv 2611.17309. Markdown edition: ~/Documents/repositories/reading-list/markdown/2026-hoover-cram-classical-energies-reasoning/paper.md (large; grep/section-read it). Core: a learned pairwise (Hopfield–Tank / mean-field) energy over M cells x C values, E = neg-entropy + 1/2 sum p_i^T K_ij p_j + B_i^T p_i; trained by pseudolikelihood (exact per-cell conditionals, no BPTT); inference by focused Gibbs search with an energy stopping threshold; App. F adds a hidden convex layer z whose minimizer is a resolvent/distance field (CRAM+z).

Our translation (new, untested — runs queued as mlq jobs 20016-20019, HalfCheetah 8M, seed 1):
- `cleanrl/ppo_continuous_action_sepclip_energy_sweep_v1.py` (trainer), `cleanrl/shared/energy_sweep.py` (torch definition + diagnostics), `cleanrl/shared/energy_sweep.c` (host sampler), `tests/test_energy_sweep.py`.
- Cells = joints, 64-bin native grid. Joint i drawn in index order from its exact Boltzmann conditional: logits = discretized Beta energy (the control's 1+softplus head) + (s_i + sum_{j<i} M_ij(s)^T psi_j(c_j)) . psi_i, with psi = [2tanh(z/2), psi1^2/2] of the base-standardized coordinate, centered under the base. One ordered masked-Gibbs sweep => exact log pi for PPO. Extra head rows start at zero readout gain (exact discretized control at init).
- Arms: full, no-unary-shape, no-coupling, both-off (discretization cost only). Reference control: `sepclip_control_head_619441fc` (last-20 return 8923 @8M; seed-to-seed/numerics noise ~470).
- The control trainer this derives from: `cleanrl/ppo_continuous_action_sepclip_critic_enn_bounded_v8.py` (its actor/PPO loop; critic is the plain SiTU ResidualMLP in ours). Batch 16384, 1 minibatch, 10 epochs, lr 2.4e-3 annealed, clip 0.2, no entropy bonus, max_grad_norm 0.5 split actor/critic.
- A first internal review already flagged: coupling also widens marginal noise (diagnostic `energy/marginal_width_ratio` added); pair signal is second-order (Hessian cross term x sigma_i sigma_j) competing with the mean signal for the clip budget; gradient through base mean/var into the Beta; zero-gain Adam start random-walks. Don't just repeat these — go deeper or disagree with evidence.

If runs `energy_sweep_v1_*` have data by the time you read (check `.venv/bin/python scripts/score_runs.py energy_sweep_v1 --env HalfCheetah-v4 --at 1M,2M,4M,8M --metrics energy/coupling_kl,energy/marginal_width_ratio,losses/entropy,losses/approx_kl`), use them.

## Deliverable (codex_critique.md, <= ~1500 words)

1. **Critique**: concrete flaws in the translation, the hypothesis, and the experimental design, ranked, each with file:line and why it matters for return. Ground claims in the gradient dynamics of PPO with this policy (what signal reaches M, its SNR vs the mean signal, interaction with the ratio clip and lr annealing).
2. **What of CRAM did we fail to use?** E.g. pseudolikelihood/local objectives, energy as a critic or as a stopping/compute signal, relaxation-time inference, hidden-layer (CRAM+z) resolvent = successor-representation-like value structure, temporal cells (action chunks over time), diversity across chains. Judge which could plausibly move HalfCheetah/Hopper/Walker scores and why.
3. **Proposals**: 2-4 concrete next versions (v2, v3 ...) ranked by expected score gain per unit compute, each with: mechanism, precise math, what changes in which file, the diagnostic that would confirm/refute it, and the predicted failure mode. At least one should be a bold departure, not a tweak.

Be specific and skeptical; prefer one well-argued idea over many vague ones.
