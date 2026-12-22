"""qsd_rlsvi_v3: a LayerNorm'd index head that keeps tracking its target, prior-0 main loop, TD decomposition.

1. NormIndexHead(norm=False) is speed_v1's IndexHead bitwise; norm=True stays exactly 0 at z = 0 and odd in z.
2. The C rollout v4 mirrors the norm (concentrations vs a float64 torch reference); index_norm=False is v3 bitwise.
3. Over many rollouts on a moving trunk (random-walk trunk weights, fresh states, real critic gbar) the v3 head
   keeps tracking its tilt target and keeps its units alive; v2's head (norm off) dies on the same stream.
4. --prior-coef 0 runs the full main() for a few iterations (compile + capture on).
5. The TD decomposition: P'_m cached at refresh equals the per-draw mean of the pair prior at the cached next
   actions, s_r is the target prior scale, and at s = s_r the stale part is 0 and the rest is the whole TD.
"""
import copy
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import cleanrl.ppo_continuous_action_qsd_rlsvi_v3 as rl
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _recompute_block_sums_kernel
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import IndexHead
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
M, K = 4, 8
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="highest", allow_tf32=False)


def make_args(**overrides):
    overrides.setdefault("compile", False)
    return rl.validate_rlsvi_args(rl._base_validate_args(rl.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_rlsvi_v3", total_timesteps=8000000, seed=1,
        env_threads=2, **overrides,
    )))


@pytest.fixture(scope="module")
def envs():
    e = make_training_env(make_args(), "test_qsd_rlsvi_v3")
    yield e
    e.close()


def make_agent(envs, **overrides):
    torch.manual_seed(1)
    agent = rl.RlsviAgent(envs, make_args(**overrides)).to(DEVICE)
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():  # trained-looking trunk, zero-init index output (as at the first index training)
        for name, p in agent.actor.named_parameters():
            if not name.startswith("index."):
                scale = p.std() if p.numel() > 1 and p.std() > 0 else 0.3
                p.add_(0.3 * torch.randn(p.shape, generator=gen).to(p) * scale)
        agent.critic.td_ms.fill_(2.0)
        agent.critic_target.td_ms.fill_(2.0)
    return agent


def make_trainer(agent, seed=1, **overrides):
    args = make_args(**overrides)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    buf.size = buf.capacity
    buf.last.fill_(buf.capacity - 1)
    t = rl.FastRlsviCritic(agent, buf, args, DEVICE)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 7)
    with torch.no_grad():
        pr = 1e-4 + 1e-2 * torch.rand(buf.capacity, device=DEVICE, generator=g)
        buf.raw_priority.copy_(pr)
        buf.recency_weight.fill_(0.85)
        buf.eff_priority.copy_(pr * 0.85)
        t.cached_sa_emb.copy_(torch.randn(t.cached_sa_emb.shape, device=DEVICE, generator=g).bfloat16())
        t.cached_sa_emb[:, t.s_dim : t.sa_dim].uniform_(-1, 1, generator=g)
        t.cached_oano.copy_(torch.randn(t.cached_oano.shape, device=DEVICE, generator=g).bfloat16())
        t.cached_oano[:, t.s_dim : t.sa_dim].uniform_(-1, 1, generator=g)
        t.cached_rew.copy_(torch.randn(t.cached_rew.shape, device=DEVICE, generator=g))
        t.cached_term.copy_((torch.rand(t.cached_term.shape, device=DEVICE, generator=g) < 0.1).float())
        x = t.cached_sa_emb[:, : t.sa_dim].float()
        t.cached_prior.copy_(agent.critic.prior(x[:, : t.s_dim], x[:, t.s_dim :]))
    _recompute_block_sums_kernel[(t.n_blocks,)](buf.eff_priority, t.block_sums, BLOCK=256)
    t.cache_generation = 1
    return t


# --- 1. head ------------------------------------------------------------------------------------------------
def test_norm_head_v2_equivalence_zero_and_odd():
    torch.manual_seed(3)
    ref = IndexHead(40, M, 64, 12).to(DEVICE)
    for norm in (False, True):
        head = rl.NormIndexHead(40, M, 64, 12, norm).to(DEVICE)
        head.load_state_dict(ref.state_dict())
        with torch.no_grad():
            for p in (head.out.weight, ref.out.weight):
                p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(1)).to(p))
            x, z = torch.randn(512, 40, device=DEVICE), torch.randn(512, M, device=DEVICE)
            out = head(x, z)
            if not norm:
                assert torch.equal(out, ref(x, z))
            else:
                assert not torch.allclose(out, ref(x, z))
            assert torch.equal(head(x, torch.zeros_like(z)), torch.zeros_like(out))
            torch.testing.assert_close(head(x, -z), -out)
    assert [n for n, _ in head.named_parameters()] == [n for n, _ in ref.named_parameters()]


def test_agent_index_head_follows_flag(envs):
    assert make_agent(envs).actor.index.norm is True
    assert make_agent(envs, index_norm=False).actor.index.norm is False


# --- 2. C rollout v4 ----------------------------------------------------------------------------------------
def _rollout_actor(norm, seed=3):
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Encoder

    torch.manual_seed(seed)
    args = types.SimpleNamespace(actor_width=256, zs_dim=256, beta_head="mode_softplus", actor_arch="tanh",
                                 actor_blocks=3, index_width=64, index_norm=norm)
    actor = rl.PairIndexedZsActor(17, 6, args, M)
    encoder = Encoder(17, 6, 256, 256)
    with torch.no_grad():
        actor.head.weight.normal_(0.0, 0.1)
        actor.head.bias.normal_(0.0, 0.1)
        for p in actor.index.parameters():
            p.normal_(0.0, 0.1)
        actor.index.x.bias.normal_(-2.0, 1.0)  # an off-centre pre-activation: the norm visibly matters
    return actor, encoder


def test_c_rollout_v4_norm_matches_torch_and_off_is_v3():
    sys.path.insert(0, str(ROOT / "tests"))
    import test_fast_fused_rollout_indexed as v1t
    from test_fast_fused_rollout_indexed import T, _bits, _engine, _rel_err, _state, _torch_concentrations, _transfer_arrays

    from cleanrl.shared.fast_fused_rollout_indexed_v3 import FusedCheetahRolloutIndexed as V3
    from cleanrl.shared.fast_fused_rollout_indexed_v4 import FusedCheetahRolloutIndexed as V4

    assignment = rl.env_vertex_assignment(v1t.E, 4, M)
    fixed = np.zeros((v1t.E, M), np.float32)
    fixed[assignment >= 0] = rl.pair_vertices(M, device="cpu").numpy()[assignment[assignment >= 0]]

    actor, encoder = _rollout_actor(norm=False)
    a = _engine(V3, actor, encoder, "mode_softplus", z_seed=99, fixed_z=fixed)
    b = _engine(V4, actor, encoder, "mode_softplus", z_seed=99, fixed_z=fixed, index_norm=False)
    try:
        for rollout in range(2):
            ra, rb = a.engine.run(T), b.engine.run(T)
            assert ra[0] == rb[0] > 0
            for name, x in _transfer_arrays(a.transfer).items():
                assert np.array_equal(_bits(x), _bits(_transfer_arrays(b.transfer)[name])), (rollout, name)
            for name, x in _state(a).items():
                assert np.array_equal(_bits(x), _bits(_state(b)[name])), (rollout, name)
    finally:
        for x in (a, b):
            x.engine.close()
            x.envs.close()

    actor, encoder = _rollout_actor(norm=True)
    s = _engine(V4, actor, encoder, "mode_softplus", z_seed=99, fixed_z=fixed, index_norm=True)
    try:
        for _ in range(2):
            assert s.engine.run(T)[0] > 0
            tr = _transfer_arrays(s.transfer)
            alpha, beta = _torch_concentrations(actor, encoder, tr["observations"], s.engine.step_z)
            assert max(_rel_err(tr["behavior_alpha"], alpha), _rel_err(tr["behavior_beta"], beta)) < 1e-4
            actor.index.norm = False  # the reference without the norm is far off: the C engine really normalizes
            alpha_off, _ = _torch_concentrations(actor, encoder, tr["observations"], s.engine.step_z)
            actor.index.norm = True
            assert _rel_err(tr["behavior_alpha"], alpha_off) > 1e-2
    finally:
        s.engine.close()
        s.envs.close()


# --- 3. tracking on a moving trunk ----------------------------------------------------------------------------
def _set_moving_target(trainer, readout, gen, rho=0.3):
    """A state-dependent, sign-changing, non-stationary tilt target (the critic's gbar moves between rollouts as the
    posterior heads refit): sigma gbar_m(s) = tanh(s A) readout_r, readout_r an AR(1) walk. alpha from the KL floor,
    exactly as IndexTrainer._compute_gbar."""
    with torch.no_grad():
        readout.mul_((1 - rho**2) ** 0.5).add_(rho * torch.randn(readout.shape, device=DEVICE, generator=gen))
        a0, b0 = rl.beta_shapes(trainer.logits0, trainer.agent.actor.beta_head)
        mu0, std0 = rl.beta_moments(a0, b0)
        feats = torch.tanh(trainer.states[:, :16] * 0.7)  # [n, 16]
        amp = torch.exp(2.0 * torch.tanh(trainer.states[:, 16:17]))  # heavy-tailed per-state magnitude
        scaled = (amp * (feats @ readout)).view(trainer.n, trainer.M, -1)  # sigma_j gbar_mj
        trainer.mu0.copy_(mu0)
        trainer.gbar.copy_(scaled / std0.unsqueeze(-2))
        trainer.alpha_floor.copy_((scaled.square().sum(-1).mean() / (2.0 * trainer.args.index_kl_max)).sqrt())
        trainer.alpha_t.copy_(trainer.alpha_floor)
        return (scaled / trainer.alpha_t).square().mean().sqrt().item()


def _moving_trunk_run(envs, norm, rollouts):
    """IndexTrainer.run_steps per rollout (captured Adam steps) on a moving target (see _set_moving_target), while
    the trunk random-walks (2% of each tensor's RMS per rollout) and the states are fresh each rollout around a
    random-walking mean."""
    agent = make_agent(envs, index_norm=norm)
    trainer = rl.IndexTrainer(agent, make_args(index_norm=norm, index_capture=True), DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    trunk = [p for n, p in agent.actor.named_parameters() if not n.startswith("index.")]
    readout = torch.randn(16, M * agent.action_dim, device=DEVICE, generator=gen)
    # visited states sit off-centre (trained tanh/zs features have consistent per-dimension signs, the regime where
    # Adam's sign-like steps on x.weight move every unit's pre-activation by ~lr sum_i |mean joint_i| per step) and
    # their distribution moves as the policy learns
    drift = 2.0 * torch.randn(agent.state_dim, device=DEVICE, generator=gen)
    history = []
    for r in range(rollouts):
        with torch.no_grad():
            for p in trunk:
                p.add_(0.02 * p.square().mean().sqrt() * torch.randn(p.shape, device=DEVICE, generator=gen))
            drift.add_(0.15 * torch.randn(agent.state_dim, device=DEVICE, generator=gen))
            obs = drift + torch.randn(trainer.n, agent.state_dim, device=DEVICE, generator=gen)
        trainer.prepare(obs, obs)
        target = _set_moving_target(trainer, readout, gen)
        lin0 = trainer.objective_fn(trainer.all_idx)[0].item()
        trainer.run_steps()
        m = trainer.measure("index/")
        history.append({
            "target": target,
            "shift": m["index/shift_over_std"].item(),
            "active": m["index/active_frac"].item(),
            "dead": m["index/dead_unit_frac"].item(),
            "gain": trainer.objective_fn(trainer.all_idx)[0].item() - lin0,
            "joint_mean_abs": trainer.joint.mean(0).abs().mean().item(),
        })
    return history


def _summary(history, last):
    tail = history[-last:]
    return {k: float(np.mean([h[k] for h in tail])) for k in tail[0]} | {
        "track": float(np.mean([h["shift"] / h["target"] for h in tail]))
    }


ROLLOUTS = 300


def test_head_tracks_target_on_moving_trunk(envs):
    hist = _moving_trunk_run(envs, True, ROLLOUTS)
    first, last = _summary(hist[:20], 20), _summary(hist, 20)
    print("v3 first", first, "\nv3 last", last)
    assert last["track"] > 0.8 * first["track"] and last["track"] > 0.6
    assert last["active"] > 0.4 and last["dead"] < 0.1
    assert last["gain"] > 0


def test_v2_head_dies_on_the_same_stream(envs):
    """The regression the norm fixes (documents that test 3 is sensitive to it): on the same stream v2's units die
    (h < -|u| on every state)."""
    hist = _moving_trunk_run(envs, False, ROLLOUTS)
    first, last = _summary(hist[:20], 20), _summary(hist, 20)
    print("v2 first", first, "\nv2 last", last)
    assert last["active"] < 0.5 * first["active"]
    assert last["dead"] > 0.4


# --- 4. prior_coef 0 main loop --------------------------------------------------------------------------------
def test_prior_coef_zero_main_runs_iterations(tmp_path):
    """Three iterations of main() with --prior-coef 0 (compile + captured graphs as in a real run)."""
    horizon = 1000 * 16
    steps = horizon + 3 * 512 * 16
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    out = subprocess.run(
        [sys.executable, "-u", "-m", "cleanrl.ppo_continuous_action_qsd_rlsvi_v3", "--env-id", "HalfCheetah-v4",
         "--num-envs", "16", "--seed", "1", "--env-threads", "2", "--compile", "--compile-mode", "reduce-overhead",
         "--prior-coef", "0", "--total-timesteps", str(steps), "--exp-name", "test_qsd_rlsvi_v3_prior0"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1500,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.count("SPS:") >= 3, out.stdout[-2000:]


# --- 5. TD decomposition -----------------------------------------------------------------------------------------
def test_td_decomposition(envs):
    agent = make_agent(envs, prior_coef=1.0)
    t = make_trainer(agent, prior_coef=1.0)
    t.add_bootstrap(0, t.buffer.capacity)
    t.target_version += 1
    t._refresh_body(refresh_policy=True, refresh_norm=False)
    torch.cuda.synchronize()
    s_r = agent.critic_target.prior_scale().item()
    assert t.refresh_prior_scale.item() == pytest.approx(s_r) and s_r > 0
    assert torch.isfinite(t.cached_next_prior).all() and t.cached_next_prior.abs().mean() > 1e-3

    names = t.metric_names

    def step(seed):
        torch.manual_seed(seed)
        t._prepare_enc_segment()
        t._crit_step_5k(1, log_metrics=True)
        torch.cuda.synchronize()
        return {n: t.metrics[names.index(n)].item() for n in names}

    m = step(5)  # pred's scale == refresh scale (td_ms unchanged since the copy until after the forward)
    for p in range(M):
        assert m[f"td_stale_prior_rms_pair{p}"] == pytest.approx(0.0, abs=1e-6)
        assert m[f"prior_resid_rms_pair{p}"] > 0
    # at s = s_r the rest is the whole (unweighted) per-pair TD
    signed = (t.pred_s - t.tgt_s.repeat_interleave(2, -1)).unflatten(-1, (M, 2))
    torch.testing.assert_close(signed.abs(), t.td_s.unflatten(-1, (M, 2)))
    np.testing.assert_allclose([m[f"td_rest_rms_pair{p}"] for p in range(M)],
                               signed.square().mean((0, 2)).sqrt().cpu().numpy(), rtol=1e-4)

    # grow the live scale 4x: the stale part is exactly gamma (1 - d)(s - s_r) P'_m on the logged rows
    with torch.no_grad():
        agent.critic.td_ms.mul_(16.0)
    td_ms_fwd = agent.critic.td_ms.item()
    m = step(6)
    s = agent.critic.prior_coef * td_ms_fwd**0.5
    assert t.fwd_td_ms.item() == pytest.approx(td_ms_fwd) and agent.critic.td_ms.item() != td_ms_fwd
    idx = t.crit_idx
    stale = t.args.gamma * (1 - t.cached_term[idx]) * (s - s_r) * t.cached_next_prior[idx]
    np.testing.assert_allclose([m[f"td_stale_prior_rms_pair{p}"] for p in range(M)],
                               stale.square().mean(0).sqrt().cpu().numpy(), rtol=1e-4)
    signed = (t.pred_s - t.tgt_s.repeat_interleave(2, -1)).unflatten(-1, (M, 2))
    np.testing.assert_allclose([m[f"td_rest_rms_pair{p}"] for p in range(M)],
                               (signed - stale.unsqueeze(-1)).square().mean((0, 2)).sqrt().cpu().numpy(), rtol=1e-4)
    assert m["prior_scale"] == pytest.approx(s) and m["prior_scale_at_refresh"] == pytest.approx(s_r)
    # independent of the decomposition code: rest = pred - (target rescored at s) on unclipped rows, where the pred
    # prior term is s p_m and the target's is gamma (1 - d) s_r P'_m -> shift both to s and difference
    p_m = t.cached_prior[idx, ::2]
    rescored = t.tgt_s + t.args.gamma * (1 - t.cached_term[idx]) * (s - s_r) * t.cached_next_prior[idx]
    rest = (t.pred_s - rescored.repeat_interleave(2, -1)).unflatten(-1, (M, 2))
    np.testing.assert_allclose([m[f"td_rest_rms_pair{p}"] for p in range(M)],
                               rest.square().mean((0, 2)).sqrt().cpu().numpy(), rtol=1e-4)
    resid = s * (p_m - t.args.gamma * (1 - t.cached_term[idx]) * t.cached_next_prior[idx])
    np.testing.assert_allclose([m[f"prior_resid_rms_pair{p}"] for p in range(M)],
                               resid.square().mean(0).sqrt().cpu().numpy(), rtol=1e-4)
