"""Contracts for qsd_fast_ens_v6's --indexed/--no-indexed switch.

1. Default (indexed) path is unchanged: v6's indexed logits and both Fisher products equal ens_v4's
   bitwise on the same trainer state (the v6 fixes do not touch the actor).
2. --no-indexed: N = N0 rows, indexed_logits is the base head, and the fp32/fp16 Fisher products match an
   fp64 J'FJv of the base actor alone, with exactly zero index-head blocks (the head never moves).
"""
import importlib.util
from pathlib import Path

import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.shared.runtime import configure_runtime

_ROOT = Path(__file__).resolve().parents[1] / "cleanrl"


def _load(stem):
    spec = importlib.util.spec_from_file_location(f"cleanrl.{stem}", _ROOT / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v6 = _load("ppo_continuous_action_qsd_fast_ens_v6")
v4 = _load("ppo_continuous_action_qsd_fast_ens_v4")
DEVICE = torch.device("cuda")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def build(module, **overrides):
    args = module._base_validate_args(module.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_fast_ens_v6_noindex",
        total_timesteps=8000000, seed=1, env_threads=2, compile=False, rank_credit=False, **overrides,
    ))
    envs = make_training_env(args, "test_qsd_fast_ens_v6_noindex")
    try:
        torch.manual_seed(1)
        agent = module.FastEnsAgent(envs, args).to(DEVICE)
    finally:
        envs.close()
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():  # a trained-looking actor: non-zero head and index output
        for p in agent.actor.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=gen).to(p) * (p.std() if p.numel() > 1 and p.std() > 0 else 0.3))
    actor = module.FastEnsActorV1(agent, args, DEVICE)
    n0, rows = actor.N0, actor.N // actor.N0
    data = torch.Generator(device=DEVICE).manual_seed(11)
    obs = torch.randn(n0, agent.state_dim, device=DEVICE, generator=data)
    native = torch.rand(n0, agent.action_dim, device=DEVICE, generator=data).clamp(0.01, 0.99)
    if rows == 2:
        z = module.sample_centered_gaussian_z((n0,), args.ensemble_heads, device=DEVICE, generator=data)
        actor.state_z[n0:].copy_(z)
        actor.row_weights[n0:].copy_(module.continuous_span_weights(z, 1.7))
    obs, native = obs.repeat(rows, 1), native.repeat(rows, 1)
    actor.load_rollout(obs, native, torch.zeros(len(obs), device=DEVICE), obs)
    return args, agent, actor


def fisher(module, actor, vec, **kw):
    exact = module._indexed_fv_fp32_exact(
        actor.w3_f32, actor.stem_w_f32, actor.obs_f32_c, actor.joint_f32_c, actor.hidden_f32_c,
        actor.stem_jac_f32_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
        actor.index_basis, vec, actor.base_weights, **kw,
    )
    fast = module._indexed_fv_fp16_scaled(
        actor.w3_f32, actor.stem_w_f16, actor.obs_c, actor.joint_c, actor.hidden_f32_c,
        actor.stem_jac_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
        actor.index_basis, vec, actor.base_weights, **kw,
    )
    return exact, fast


def test_default_path_matches_ens_v4():
    _, _, a6 = build(v6)
    _, _, a4 = build(v4)
    assert v6.Args.indexed is True and a6.N == 2 * a6.N0
    for name in ("observations", "state_z", "row_weights", "xx_f32", "yy_f32", "xy_f32", "trunk_jac_f32"):
        assert torch.equal(getattr(a6, name), getattr(a4, name)), name
    for b6, b4 in zip(a6.index_basis, a4.index_basis):
        assert torch.equal(b6, b4)
    with torch.no_grad():
        assert torch.equal(
            v6.indexed_logits(a6.parameters, a6.observations, a6.actor_zs, a6.state_z, a6.N0),
            v4.indexed_logits(a4.parameters, a4.observations, a4.actor_zs, a4.state_z, a4.N0),
        )
    vec = torch.randn(a6.size, device=DEVICE, dtype=torch.float64, generator=torch.Generator(device=DEVICE).manual_seed(3))
    for f6, f4 in zip(fisher(v6, a6, vec), fisher(v4, a4, vec)):
        assert torch.equal(f6, f4)
    assert a6.grad_chunk == a4.grad_chunk


def test_no_indexed_fisher_is_the_base_actor():
    args, agent, actor = build(v6, indexed=False)
    assert actor.N == actor.N0 and not actor.indexed
    with torch.no_grad():
        base = agent.actor(actor.observations, actor.actor_zs)
        torch.testing.assert_close(
            v6.indexed_logits(actor.parameters, actor.observations, actor.actor_zs, actor.state_z, actor.N0),
            base, rtol=1e-5, atol=1e-5,
        )
    weights = tuple(w.double() for w in actor.base_weights)
    obs, zs, z = actor.observations.double(), actor.actor_zs.double(), actor.state_z.double()
    f = lambda *w: v6.indexed_logits(w, obs, zs, z, actor.N0)  # noqa: E731
    vec = torch.randn(actor.size, device=DEVICE, dtype=torch.float64, generator=torch.Generator(device=DEVICE).manual_seed(3))
    tangent = tuple(t.double() for t in v6.split_actor(vec, actor.base_weights))
    logits, dl = torch.func.jvp(f, weights, tangent)
    dx, dy = dl.chunk(2, -1)
    xx, yy, xy = (m.double() for m in (actor.xx_f32, actor.yy_f32, actor.xy_f32))
    n = logits.shape[0]
    _, pullback = torch.func.vjp(f, *weights)
    ref = v6.flat_actor(pullback(torch.cat(((xx * dx + xy * dy) / n, (xy * dx + yy * dy) / n), -1)))
    index_start = sum(p.numel() for p in actor.parameters[:6])
    assert ref.norm() > 0 and torch.count_nonzero(ref[index_start:]) == 0
    exact, fast = fisher(v6, actor, vec, indexed=False)
    for name, candidate, tol in (("fp32", exact, 1e-4), ("fp16", fast, 3e-2)):
        assert float((candidate - ref).norm() / ref.norm()) < tol, name
        assert torch.count_nonzero(candidate[index_start:]) == 0, name
