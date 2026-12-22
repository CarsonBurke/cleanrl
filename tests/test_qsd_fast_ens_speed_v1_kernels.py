"""Parity of qsd_fast_ens_speed_v1's retuned critic/encoder kernels against the frozen v7 engine.

The speed copy only changes launch configs (num_warps/num_stages), software-pipelined K loops and dead-store
removal, so from identical state every output must match v7 up to fp32 accumulation order: bf16 activations
within one rounding step, fp32 Adam state to ~1e-5 relative (the first Adam step is m / sqrt(v) ~ sign(g),
so masters are compared through the moments).
"""
import importlib.util
import os
from pathlib import Path

import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _recompute_block_sums_kernel
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime

ROOT = Path(__file__).resolve().parents[1]


def _load(path):
    spec = importlib.util.spec_from_file_location(f"cleanrl.{Path(path).stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ref = _load(ROOT / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v7.py")
fast = _load(os.environ.get("QSD_FAST_ENS_TRAINER", ROOT / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_speed_v1.py"))
DEVICE = torch.device("cuda")

CRIT_BF16 = ("h0_s", "p1_s", "h1_s", "p2_s", "h2_s", "dp2_s", "dp1_s", "dp0_s")
CRIT_F32 = ("p0_s", "d0i_s", "td_s", "pred_s")
ENC_BF16 = ("ep1_s", "eh1_s", "ep2_s", "eh2_s", "ezso_s", "ezain_s", "ezp1_s", "ezh1_s", "ezp2_s", "ezh2_s",
            "edpred_s", "edzp2_s", "edzp1_s", "edp3_s", "edp2_s", "edp1_s")
ENC_F32 = ("ep3_s", "edinv_s", "ezsn_s")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def make_args(mod):
    return mod._base_validate_args(mod.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_fast_ens_speed_v1_kernels", total_timesteps=8000000,
        seed=1, env_threads=2, compile=False, actor_width=256, num_steps=512, history_span=8, history_decay=0.7071,
        critic_updates_per_rollout=2048,
    ))


def make_trainer(mod, envs, seed=1):
    args = make_args(mod)
    torch.manual_seed(seed)
    agent = mod.FastEnsAgent(envs, args).to(DEVICE)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    buf.size = buf.capacity
    buf.last.fill_(buf.capacity - 1)
    t = mod.FastEnsCriticV1(agent, buf, args, DEVICE)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 7)
    with torch.no_grad():
        pr = 1e-4 + 1e-2 * torch.rand(buf.capacity, device=DEVICE, generator=g)
        buf.raw_priority.copy_(pr)
        buf.recency_weight.fill_(0.85)
        buf.eff_priority.copy_(pr * 0.85)
        t.cached_sa_emb.copy_(torch.randn(t.cached_sa_emb.shape, device=DEVICE, generator=g).bfloat16())
        t.cached_sa_emb[:, t.s_dim : t.sa_dim].uniform_(-1, 1, generator=g)
        t.cached_oano.copy_(torch.randn(t.cached_oano.shape, device=DEVICE, generator=g).bfloat16())
        t.cached_targets.copy_(torch.randn(t.cached_targets.shape, device=DEVICE, generator=g) * 10.0)
        x = t.cached_sa_emb[:, : t.sa_dim].float()
        t.cached_prior.copy_(agent.critic.prior(x[:, : t.s_dim], x[:, t.s_dim :]))
        agent.critic.td_ms.fill_(4.0)
    _recompute_block_sums_kernel[(t.n_blocks,)](buf.eff_priority, t.block_sums, BLOCK=256)
    t.cache_generation = 1  # keep these caches: capture() must not refresh them from the empty buffer
    torch.manual_seed(seed + 11)
    t._prepare_enc_segment()
    return t


@pytest.fixture(scope="module")
def pair():
    args = make_args(ref)
    envs = make_training_env(args, "test_qsd_fast_ens_speed_v1_kernels")
    yield lambda: (make_trainer(ref, envs), make_trainer(fast, envs))
    envs.close()


def assert_bf16_close(a, b, what):
    """Rounding-level agreement: each entry within one bf16 step of itself plus two steps of the tensor's RMS
    (an upstream 1-ulp flip moves a cancelling pre-activation by ~ulp x weight), rare flips, tiny norm error."""
    a, b = a.float(), b.float()
    rms = b.square().mean().sqrt()
    tol = torch.maximum(a.abs(), b.abs()) * 2.0**-7 + rms * 2.0**-6
    diff = (a - b).abs()
    flips = (a != b).float().mean().item()
    err = rel_err(a, b)
    print(f"  {what}: bf16 flips {flips:.2e}  rel err {err:.2e}  max excess {(diff / tol).max().item():.3f}")
    assert (diff <= tol).all(), f"{what}: max excess {(diff / tol).max().item():.3f}"
    assert flips < 0.05, f"{what}: {flips:.4f} of entries differ"
    assert err < 2e-3, f"{what}: rel err {err:.3e}"


def rel_err(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def assert_rel(a, b, what, tol):
    e = rel_err(a, b)
    print(f"  {what}: rel err {e:.2e}")
    assert e < tol, f"{what}: rel err {e:.3e}"
    return e


def check_adam(oa, ob, what, tol):
    assert_rel(ob.m, oa.m, f"{what} m", tol)
    assert_rel(ob.v, oa.v, f"{what} v", 2 * tol)
    # Update = lr m_hat / (sqrt(v_hat) + eps): equal-sign moments give updates within the moment error.
    assert_rel(ob.master, oa.master, f"{what} master", 1e-4)  # step-1 updates are ~lr sign(g): tiny g may flip
    assert torch.equal(ob.shadow, ob.master.bfloat16())


def test_critic_step_matches_v7(pair):
    tA, tB = pair()
    master0 = tA.critic_opt.master.clone()
    for t in (tA, tB):
        torch.manual_seed(123)
        t._crit_step_5k(1, log_metrics=False)
    torch.cuda.synchronize()
    assert torch.equal(tA.crit_idx, tB.crit_idx)
    assert torch.equal(tA.sa_s, tB.sa_s) and torch.equal(tA.tgt_s, tB.tgt_s)
    for n in CRIT_BF16:
        assert_bf16_close(getattr(tB, n), getattr(tA, n), n)
    for n in CRIT_F32:
        assert_rel(getattr(tB, n), getattr(tA, n), n, 1e-5)
    # in1's h0 columns of every head, and the gathered embedding columns, are what dW reads.
    assert_bf16_close(tB.dpred_s, tA.dpred_s, "dpred")
    check_adam(tA.critic_opt, tB.critic_opt, "critic", 2e-3)
    step_a, step_b = tA.critic_opt.master - master0, tB.critic_opt.master - master0
    assert ((step_a - step_b).abs() <= 1e-3 * tA.critic_opt.lr + 1e-12).float().mean() > 0.99
    assert_rel(tB.buffer.raw_priority, tA.buffer.raw_priority, "raw priority", 1e-6)
    assert_rel(tB.agent.critic.td_ms, tA.agent.critic.td_ms, "td_ms", 1e-6)


def test_encoder_step_matches_v7(pair):
    tA, tB = pair()
    tB.enc_seg_idx.copy_(tA.enc_seg_idx)  # _prepare_enc_segment's cumsum/searchsorted is not run-to-run exact
    master0 = tA.encoder_opt.master.clone()
    for t in (tA, tB):
        t._enc_step_4k(1, log_loss=True)
    torch.cuda.synchronize()
    assert torch.equal(tA.obs_s, tB.obs_s)
    for n in ENC_BF16:
        assert_bf16_close(getattr(tB, n), getattr(tA, n), n)
    for n in ENC_F32:
        assert_rel(getattr(tB, n), getattr(tA, n), n, 1e-5)
    assert_rel(tB.enc_loss_acc, tA.enc_loss_acc, "enc loss", 1e-5)
    check_adam(tA.encoder_opt, tB.encoder_opt, "encoder", 2e-3)
    step_a, step_b = tA.encoder_opt.master - master0, tB.encoder_opt.master - master0
    assert ((step_a - step_b).abs() <= 1e-3 * tA.encoder_opt.lr + 1e-12).float().mean() > 0.99


def sync_sampling_state(src, dst):
    """Inverse-CDF sampling is chaotic in the priorities (a rounding-level change of one row shifts every later
    cumulative boundary; v7 against itself diverges the same way through float atomics), so the parameter
    trajectories are compared on identical sampled rows: the sampler state is copied before each step."""
    for a, b in ((src.buffer.raw_priority, dst.buffer.raw_priority), (src.buffer.eff_priority, dst.buffer.eff_priority),
                 (src.block_sums, dst.block_sums), (src.agent.critic.td_ms, dst.agent.critic.td_ms)):
        b.copy_(a)


def test_repeated_and_captured_steps_track_v7(pair):
    """16 eager joint steps (both streams) on identical sampled rows, then one replay of the captured single
    joint graph: parameters agree within accumulated rounding. Eager steps run first: after a graph replay the
    global generator is not re-seedable into an identical eager stream across trainers."""
    tA, tB = pair()
    tB.enc_seg_idx.copy_(tA.enc_seg_idx)
    for i in range(16):
        sync_sampling_state(tA, tB)
        for t in (tA, tB):
            torch.manual_seed(100 + i)
            t._run_joint_steps(1)
        torch.cuda.synchronize()
        assert torch.equal(tA.crit_idx, tB.crit_idx)
    for oa, ob, what in ((tA.critic_opt, tB.critic_opt, "critic"), (tA.encoder_opt, tB.encoder_opt, "encoder")):
        # Adam steps are ~lr sign(m) early on: near-zero gradients flip at rounding level and accumulate.
        assert_rel(ob.master, oa.master, f"{what} master", 5e-4)
        assert_rel(ob.m, oa.m, f"{what} m", 2e-2)
    for t in (tA, tB):
        torch.manual_seed(5)
        t.capture()
    tB.enc_seg_idx.copy_(tA.enc_seg_idx)
    sync_sampling_state(tA, tB)
    for t in (tA, tB):
        torch.manual_seed(6)
        t.joint_single_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(tA.crit_idx, tB.crit_idx)
    for oa, ob, what in ((tA.critic_opt, tB.critic_opt, "critic"), (tA.encoder_opt, tB.encoder_opt, "encoder")):
        assert_rel(ob.master, oa.master, f"{what} master (graph)", 5e-4)
        assert_rel(ob.m, oa.m, f"{what} m (graph)", 2e-2)
