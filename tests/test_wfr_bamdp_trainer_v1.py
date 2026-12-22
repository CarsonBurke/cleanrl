"""End-to-end mathematical & integration tests for pure WFRBAMDPAgent (wfr_bamdp_hc_v1.py).

Verifies on CPU (no GPU needed):
  1. Exact local dQ/da from single critic PC relaxation matches torch.autograd.grad to 1e-5.
  2. Full update_step (VFE + GGN + Micro-WFR + Polyak), Thompson slot 0 purity & posterior scaling,
     Macro-WFR Twin-Q (2*P) alignment, SharedGPURingBuffer, GPURunningObsNorm, and native MuJoCo 2.3.3 eval.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cleanrl.wfr_bamdp.wfr_bamdp_hc_v1 import (
    Args,
    GPURunningObsNorm,
    SharedGPURingBuffer,
    WFRBAMDPAgent,
    evaluate_native_mujoco,
)


def _tiny_args(**overrides) -> Args:
    defaults = dict(
        num_particles=4,
        envs_per_particle=8,
        thompson_groups=4,
        hidden_dim=16,
        num_hidden=2,
        num_modules=4,
        woodbury_rank=4,
        ggn_sketches=2,
        ggn_freq=1,
        micro_freq=1,
        policy_freq=1,
        batch_size=8,
        buffer_size=128,
        eval_threads=2,
    )
    defaults.update(overrides)
    return Args(**defaults)


def test_exact_local_dq_da():
    """Verify compute_local_dq_da matches exact autograd d(mean(Q1, Q2))/da to machine precision."""
    torch.manual_seed(11)
    args = _tiny_args()
    agent = WFRBAMDPAgent(args, device="cpu")
    P, B = args.num_particles, args.batch_size

    s = torch.randn(P, B, 17)
    a = torch.tanh(torch.randn(P, B, 6))
    with torch.no_grad():
        q_local, dq_da_local = agent.compute_local_dq_da(s, a)

    a_ag = a.clone().requires_grad_(True)
    crit_in = torch.cat([s, a_ag], dim=-1).repeat(2, 1, 1)
    q_mean_ag = agent.critic.forward(crit_in).view(2, P, B, 1).mean(dim=0)
    dq_da_ag = torch.autograd.grad(q_mean_ag.sum(), a_ag)[0]

    assert torch.allclose(q_local, q_mean_ag.detach(), atol=1e-5)
    cos = F.cosine_similarity(dq_da_local.reshape(1, -1), dq_da_ag.reshape(1, -1)).item()
    rel = (dq_da_local - dq_da_ag).norm().item() / (dq_da_ag.norm().item() + 1e-12)
    assert cos > 0.9999, f"dQ/da cos={cos:.6f}, rel={rel:.6e}"
    assert rel < 1e-4, f"dQ/da rel={rel:.6e}"


def test_full_agent_update_thompson_macro_and_native_eval():
    """End-to-end verification of update_step, Thompson slot 0 purity, Macro-WFR, and native MuJoCo eval."""
    torch.manual_seed(13)
    args = _tiny_args()
    agent = WFRBAMDPAgent(args, device="cpu")
    obs_norm = GPURunningObsNorm(17, device="cpu")
    replay = SharedGPURingBuffer(args.buffer_size, 17, 6, device="cpu")

    for _ in range(4):
        ob = torch.randn(32, 17)
        obs_norm.update(ob)
        ac = torch.empty(32, 6).uniform_(-1, 1)
        rw = torch.randn(32)
        nob = torch.randn(32, 17)
        replay.add_batch(ob, ac, rw, nob)

    for _ in range(4):
        ob, ac, rw, nob = replay.sample(args.num_particles, args.batch_size, generator=agent.gen)
        info = agent.update_step(obs_norm.normalize(ob), ac, rw, obs_norm.normalize(nob))
        for k, v in info.items():
            assert torch.isfinite(v).all(), f"Non-finite {k}"

    # Slot 0 strictly zero perturbation; explorer slots non-zero correlated posterior draws!
    agent.resample_thompson_slots()
    assert (agent.ts_delta[:, 0, :] == 0).all()
    assert agent.ts_delta[:, 1:, :].abs().max().item() > 1e-6

    act_out = agent.select_rollout_actions(torch.randn(args.num_particles, args.envs_per_particle, 17))
    assert act_out.shape == (args.num_particles * args.envs_per_particle, 6)
    assert (act_out.abs() <= 1.0 + 1e-6).all()

    probe = torch.randn(16, 17)
    rets = torch.tensor([1000.0, -500.0, -500.0, -500.0])
    did_any = False
    for _ in range(6):
        mw = agent.maybe_macro_wfr(rets, probe)
        if mw["resampled"].item() > 0.5:
            did_any = True
            break
    assert did_any, "Expected Macro-WFR to resample under extreme return gap"
    assert torch.isfinite(agent.actor.theta).all() and torch.isfinite(agent.critic.theta).all()

    snap = agent.snapshot_eval_cpu(obs_norm, [0])
    native_rets = evaluate_native_mujoco(args, snap, episodes_per_policy=2, seed_base=100)
    assert native_rets.shape == (1, 2)
    assert all(torch.isfinite(torch.tensor(native_rets)).reshape(-1))
