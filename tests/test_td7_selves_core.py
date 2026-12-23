"""Unit tests (CPU + CUDA) for cleanrl/td7/selves/selves_core.py and td7_selves_v4_repr_check.py."""

import importlib.util
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.shared.graph_step import capture_steps
from cleanrl.td7.selves.selves_core import (
    OBS_MODES,
    Actor,
    Encoder,
    EnsembleActor,
    EnsembleCritic,
    EnsembleLinear,
    HierarchicalLAPBuffer,
    HostEnsemblePolicy,
    HostGPIPolicy,
    HostObsEncoder,
    HostPolicy,
    HostWhitener,
    MultiStepGraphRunner,
    ObsEncoder,
    OnlineDriftDetector,
    OnlineSPDWhitener,
    PerComponentTargetBounds,
    RadialTargetBounds,
    RewardOrthogonalizer,
    StationaryFeatureScaler,
    TwinCritic,
    apply_matrix_popart_,
    evaluate_policy_side_gpi,
    expand_self_wants,
    expand_self_wants_np,
    judge,
    make_orthogonal_matrix,
    policy_side_gpi,
    project_orthogonal_to_reward,
)


def _load_v4_module():
    spec = importlib.util.spec_from_file_location("v4_repr", "cleanrl/td7/selves/td7_selves_v4_repr_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _devices():
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


# ---------------------------------------------------------------------------
# 1. HierarchicalLAPBuffer correctness, duplicate safety, & CUDA graph safety
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", _devices())
def test_hierarchical_lap_distribution_matches_cumsum(device):
    torch.manual_seed(123)
    capacity = 500
    block_size = 64
    buf = HierarchicalLAPBuffer(capacity, row_dim=4, max_episode_steps=32, device=device, block_size=block_size)

    size = 350
    prio = torch.exp(torch.linspace(-2.0, 2.5, size, device=device))
    prio[10:25] = 0.0
    prio[64:128] = 0.0
    prio[200] = 40.0
    buf.set_all_priorities(prio)

    assert torch.allclose(buf.block_sums, buf.priorities.sum(dim=1), atol=1e-4, rtol=1e-5)
    assert torch.allclose(buf.block_maxs, buf.priorities.amax(dim=1), atol=0.0)

    n_draws = 200_000
    batch = 4096
    counts = torch.zeros(capacity, dtype=torch.float64, device=device)
    remaining = n_draws
    while remaining > 0:
        b = min(batch, remaining)
        ind = buf.sample_indices(b)
        assert int(ind.min().item()) >= 0
        assert int(ind.max().item()) < size
        counts.scatter_add_(0, ind, torch.ones(b, dtype=torch.float64, device=device))
        remaining -= b

    assert counts[10:25].sum().item() == 0.0
    assert counts[64:128].sum().item() == 0.0
    assert counts[size:].sum().item() == 0.0

    emp = (counts[:size] / n_draws).cpu().numpy()
    exact = (prio / prio.sum()).double().cpu().numpy()
    assert 0.5 * float(np.abs(emp - exact).sum()) < 0.015
    assert float(np.abs(emp - exact).max()) < 0.005


@pytest.mark.parametrize("device", _devices())
def test_hierarchical_lap_duplicate_updates_and_wraparound_zero_drift(device):
    torch.manual_seed(7)
    capacity = 150
    block_size = 32
    buf = HierarchicalLAPBuffer(capacity, row_dim=8, max_episode_steps=40, device=device, block_size=block_size)

    rng = np.random.default_rng(7)
    for _ in range(6):
        for _ in range(37):
            s = rng.standard_normal(2).astype(np.float32)
            a = rng.standard_normal(2).astype(np.float32)
            ns = rng.standard_normal(2).astype(np.float32)
            buf.stage(s, a, ns, float(rng.standard_normal()), 0.0)
        uploaded = buf.flush()
        assert uploaded.shape == (37, 8)
        assert torch.allclose(buf.block_sums, buf.priorities.sum(dim=1), atol=1e-5)
        assert torch.allclose(buf.block_maxs, buf.priorities.amax(dim=1), atol=0.0)

    assert buf.size == capacity

    for _ in range(300):
        ind = torch.randint(0, 20, (64,), device=device, dtype=torch.int64)
        new_p = torch.rand(64, device=device) * 10.0 + 1.0
        buf.update_priorities(ind, new_p)

    buf.refresh_max_priority()
    assert (buf.block_sums - buf.priorities.sum(dim=1)).abs().max().item() < 1e-4
    assert (buf.block_maxs - buf.priorities.amax(dim=1)).abs().max().item() == 0.0
    assert abs(buf.max_priority.item() - buf.priorities.max().item()) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hierarchical_lap_cuda_graph_safe():
    device = torch.device("cuda")
    buf = HierarchicalLAPBuffer(10_000, row_dim=6, max_episode_steps=100, device=device, block_size=128)
    buf.storage[:5000].normal_()
    buf.set_all_priorities(torch.rand(5000, device=device) + 1.0)

    p_dummy = nn.Parameter(torch.zeros(4, device=device))
    opt = torch.optim.Adam([p_dummy], lr=1e-3, fused=True)
    out_batch = torch.zeros(64, 6, device=device)

    def step():
        batch, ind = buf.sample(64)
        out_batch.copy_(batch)
        new_p = torch.rand(64, device=device) * 3.0 + 1.0
        buf.update_priorities(ind, new_p)
        buf.refresh_max_priority()
        opt.zero_grad(set_to_none=False)
        (p_dummy.pow(2).sum() + batch.sum() * 0.0).backward()
        opt.step()

    snap_prio = buf.priorities.clone()
    graphs = capture_steps([step], optimizers=[opt], state_tensors=[*buf.state_tensors(), out_batch])
    assert torch.allclose(buf.priorities, snap_prio)

    for _ in range(50):
        graphs[0].replay()
    torch.cuda.synchronize()
    assert (buf.block_sums - buf.priorities.sum(dim=1)).abs().max().item() < 1e-3
    assert (buf.block_maxs - buf.priorities.amax(dim=1)).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 2. OnlineSPDWhitener, HostWhitener, & apply_matrix_popart_
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", _devices())
def test_online_spd_whitener_equivariance_trust_region_and_popart_identity(device):
    torch.manual_seed(17)
    d = 12
    delta_max = 0.10
    q_np = make_orthogonal_matrix(d, seed=33)
    q = torch.from_numpy(q_np).to(device)

    # Anisotropic initial data with mixed scales + offsets.
    scales = torch.logspace(-1.0, 1.5, d, device=device)
    x0 = torch.randn(512, d, device=device) * scales + torch.linspace(-2.0, 3.0, d, device=device)
    x0_rot = x0 @ q.T

    w_base = OnlineSPDWhitener(d, device=device, delta_max=delta_max, tau_log=0.10, reg=1e-4, center=True, mu_tau=0.05)
    w_rot = OnlineSPDWhitener(d, device=device, delta_max=delta_max, tau_log=0.10, reg=1e-4, center=True, mu_tau=0.05)
    w_base.init_from_samples(x0)
    w_rot.init_from_samples(x0_rot)

    # Exact O(d) equivariance at init: W(Q x) = Q W(x) Q^T and transform(Q x) = transform(x) Q^T!
    assert torch.allclose(w_rot.W, q @ w_base.W @ q.T, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w_rot.mu, q @ w_base.mu, atol=1e-4, rtol=1e-4)
    x_probe = torch.randn(32, d, device=device) * 4.0
    u_old = w_base.transform(x_probe)
    assert torch.allclose(w_rot.transform(x_probe @ q.T), u_old @ q.T, atol=1e-4, rtol=1e-4)

    # Apply a massive 500x variance shock (simulating rolling onset!) + mean shift.
    x_shock = torch.randn(256, d, device=device) * scales
    x_shock[:, 1] *= 500.0  # 250,000x covariance spike along dim 1!
    x_shock[:, 3] *= 0.01  # 10,000x variance collapse along dim 3!
    x_shock = x_shock + 20.0
    x_shock_rot = x_shock @ q.T

    M_base, d_base = w_base.update_from_samples(x_shock, update_mu=True)
    M_rot, d_rot = w_rot.update_from_samples(x_shock_rot, update_mu=True)

    # 1. Strict singular-value trust-region bound [exp(-0.5*delta_max), exp(+0.5*delta_max)]!
    # Run svdvals on CPU so this test assertion itself does not lazily load libcusolver.so.
    svals = torch.linalg.svdvals(M_base.cpu())
    lo_bound = math.exp(-0.5 * delta_max)
    hi_bound = math.exp(0.5 * delta_max)
    assert float(svals.min().item()) >= lo_bound - 1e-4, f"min sval {svals.min().item()} < {lo_bound}"
    assert float(svals.max().item()) <= hi_bound + 1e-4, f"max sval {svals.max().item()} > {hi_bound}"

    # 2. Exact algebraic PopArt identity: u_new == u_old @ M.T + d_shift!
    u_new = w_base.transform(x_probe)
    u_pred = u_old @ M_base.T + d_base
    assert torch.allclose(u_new, u_pred, atol=1e-4, rtol=1e-4)

    # 3. Exact O(d) equivariance preserved AFTER the shock update!
    assert torch.allclose(w_rot.W, q @ w_base.W @ q.T, atol=1e-4, rtol=1e-4)
    assert torch.allclose(M_rot, q @ M_base @ q.T, atol=1e-4, rtol=1e-4)
    assert torch.allclose(d_rot, q @ d_base, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w_rot.transform(x_probe @ q.T), u_new @ q.T, atol=1e-4, rtol=1e-4)

    # 4. State-dict round-trip and HostWhitener parity!
    state = w_base.state_dict_tensors()
    w_copy = OnlineSPDWhitener(d, device=device, delta_max=delta_max, tau_log=0.10, reg=1e-4, center=True)
    w_copy.load_state_dict_tensors(state)
    assert torch.allclose(w_copy.transform(x_probe), u_new, atol=1e-6)

    # 5. Regression: on CUDA, small (d<=256) float64 cov/eigh runs on CPU while keeping device
    # mirrors in sync — preventing ~260MB cuBLAS-FP64 + cuSOLVER host RSS explosions!
    if device.type == "cuda":
        assert w_base._math_device == torch.device("cpu")
        assert w_base._mu64.device.type == "cuda" and w_base._w64.device.type == "cuda"
        assert w_base.W.device.type == "cuda" and w_base.mu.device.type == "cuda"

        def _rss_mb() -> float:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
            return 0.0

        big_x = torch.randn(25_000, d, device=device)
        torch.cuda.synchronize()
        rss_before = _rss_mb()
        w_big = OnlineSPDWhitener(d, device=device, delta_max=delta_max, tau_log=0.10, reg=1e-4, center=True)
        w_big.init_from_samples(big_x)
        w_big.update_from_samples(big_x[:1000])
        torch.cuda.synchronize()
        rss_delta = _rss_mb() - rss_before
        assert rss_delta < 40.0, f"OnlineSPDWhitener CUDA init/update spiked host RSS by {rss_delta:.1f} MB!"

        # Also verify StationaryFeatureScaler & RewardOrthogonalizer offload float64 math to CPU on CUDA.
        sc = StationaryFeatureScaler(d, device=device, unit_scale=True)
        assert sc._math_device == torch.device("cpu")
        sc.update(big_x[:1000], torch.randn(1000, device=device))
        assert sc.mean.device.type == "cuda" and sc.scale.device.type == "cuda"

        ro = RewardOrthogonalizer(d, device=device, track_cov=True)
        assert ro._math_device == torch.device("cpu")
        ro.update(big_x[:1000], torch.randn(1000, device=device))
        w_r = ro.reward_direction()
        assert w_r.device.type == "cuda" and w_r.shape == (d,)

    host_w = HostWhitener(w_base)
    x_np = x_probe.cpu().numpy()
    assert np.allclose(host_w(x_np), u_new.cpu().numpy(), atol=1e-5)
    assert np.allclose(host_w(x_np[0]), u_new[0].cpu().numpy(), atol=1e-5)


@pytest.mark.parametrize("use_h_idx", [False, True])
def test_apply_matrix_popart_exact_on_linear_and_ensemble_linear(use_h_idx):
    torch.manual_seed(21)
    h_dim, d = 32, 6
    # Layout: [pay (0) | vec (1..1+d) | survival H (1+d)]
    out_dim = 1 + d + 1
    vec_slice = slice(1, 1 + d)
    h_idx = (1 + d) if use_h_idx else None

    M = torch.randn(d, d) * 0.3 + torch.eye(d)
    d_shift = torch.randn(d) * 0.7

    # 1. nn.Linear
    lin = nn.Linear(h_dim, out_dim)
    x_h = torch.randn(16, h_dim)
    with torch.no_grad():
        y_old = lin(x_h).clone()
    apply_matrix_popart_(lin, M, d_shift, vec_slice=vec_slice, h_idx=h_idx)
    with torch.no_grad():
        y_new = lin(x_h)

    assert torch.allclose(y_new[:, 0], y_old[:, 0], atol=1e-6)
    assert torch.allclose(y_new[:, -1], y_old[:, -1], atol=1e-6)
    if use_h_idx:
        expected_vec = y_old[:, vec_slice] @ M.T + y_old[:, h_idx : h_idx + 1] * d_shift.unsqueeze(0)
    else:
        expected_vec = y_old[:, vec_slice] @ M.T + d_shift.unsqueeze(0)
    assert torch.allclose(y_new[:, vec_slice], expected_vec, atol=1e-5)

    # 2. EnsembleLinear
    m_ens = 8
    elin = EnsembleLinear(m_ens, h_dim, out_dim)
    x_eh = torch.randn(m_ens, 16, h_dim)
    with torch.no_grad():
        ey_old = elin(x_eh).clone()
    apply_matrix_popart_(elin, M, d_shift, vec_slice=vec_slice, h_idx=h_idx)
    with torch.no_grad():
        ey_new = elin(x_eh)

    assert torch.allclose(ey_new[..., 0], ey_old[..., 0], atol=1e-6)
    assert torch.allclose(ey_new[..., -1], ey_old[..., -1], atol=1e-6)
    if use_h_idx:
        expected_evec = torch.matmul(ey_old[..., vec_slice], M.T) + ey_old[..., h_idx : h_idx + 1] * d_shift.view(1, 1, -1)
    else:
        expected_evec = torch.matmul(ey_old[..., vec_slice], M.T) + d_shift.view(1, 1, -1)
    assert torch.allclose(ey_new[..., vec_slice], expected_evec, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. ObsEncoder & HostObsEncoder: all 7 modes, O(d) equivariance, param split
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", OBS_MODES)
def test_obs_encoder_modes_and_host_parity(mode):
    torch.manual_seed(0)
    obs_dim = 17
    enc = ObsEncoder(obs_dim, mode=mode, lin_dim=32, n_fourier=32, drift_max_modes=2, init_seed=42)
    if enc.uses_zca:
        w = OnlineSPDWhitener(obs_dim, device="cpu")
        w.init_from_samples(torch.randn(256, obs_dim) * torch.linspace(0.5, 4.0, obs_dim))
        enc.sync_zca_from_(w)
    if enc.uses_drift:
        det = OnlineDriftDetector(obs_dim, lag_short=10, lag_long=50, t_skip=10, max_modes=2, ema_tau=0.2)
        t = np.arange(300, dtype=np.float64)
        ep = np.random.default_rng(3).standard_normal((300, obs_dim)) * 0.2
        ep[:, 1] = 0.7 * t + 0.05 * np.sin(t)
        det.update_episode(ep)
        enc.sync_drift_from_(det)

    host = HostObsEncoder(enc)
    host.refresh()

    expected_dim = {
        "raw": 17,
        "sincos_pitch": 18,
        "perdim_fourier": 51,
        "rotinv_fourier": 96,
        "zca": 17,
        "zca_fourier": 17 + 64,
        "drift_fourier": 17 + 4,
    }[mode]
    assert enc.out_dim == expected_dim

    # Parameter partition check.
    f_params = enc.fourier_parameters()
    nf_params = enc.non_fourier_parameters()
    all_req = [p for p in enc.parameters() if p.requires_grad]
    assert len(f_params) + len(nf_params) == len(all_req)
    assert {id(p) for p in f_params}.isdisjoint({id(p) for p in nf_params})
    if mode in ("rotinv_fourier", "zca_fourier"):
        assert len(f_params) == 2
    else:
        assert len(f_params) == 0

    x_np = np.random.default_rng(1).standard_normal((13, obs_dim)).astype(np.float32) * 3.0
    x_np[:, 1] = np.linspace(-200.0, 200.0, 13)
    with torch.no_grad():
        y_torch = enc(torch.from_numpy(x_np)).numpy()
    y_host_2d = host(x_np)
    y_host_1d = np.stack([host(row) for row in x_np], axis=0)

    assert y_torch.shape == (13, expected_dim)
    assert np.isfinite(y_torch).all()
    assert np.allclose(y_torch, y_host_2d, atol=1e-4, rtol=1e-4)
    assert np.allclose(y_torch, y_host_1d, atol=1e-4, rtol=1e-4)

    if mode == "sincos_pitch":
        v4 = _load_v4_module()
        assert np.allclose(y_torch, v4.sense(x_np), atol=1e-6)


def test_online_drift_detector_and_drift_fourier_equivariance_and_lockon():
    """Verify privilege-free Hurst ballistic scaling SFA (`drift_fourier`):
    1. Zero false trigger (g0 == 0) on real HalfCheetah-v4 random episodes AND on 20 consecutive
       pure upright episodes (ZERO random eps!) with strong t=0..100 `vx: 0->14 m/s` startup transient!
    2. Immediate lock-on (g0 == 1.0, |p0 . Q e1| > 0.999, |p0 . Q e_vx| < 0.02) after 1 rotated
       rolling episode mixed with 20 upright episodes.
    3. Exact O(d) equivariance (including canonical sign!) of OnlineDriftDetector, ObsEncoder,
       and HostObsEncoder under Q, zero `mu * W` drift phantom, and sign continuity under reversal.
    4. Zero CUDA float64 kernels / bounded host RSS when fed GPU tensors.
    """
    import gymnasium as gym

    obs_dim = 17
    q_np = make_orthogonal_matrix(obs_dim, seed=123, dtype=np.float64)
    q_f32 = torch.from_numpy(q_np.astype(np.float32))
    rng = np.random.default_rng(7)

    # 1. Real HalfCheetah-v4 random episodes: zero false trigger (diffusive H=0.5 ~ 5 << lam_lo=12).
    det_hc = OnlineDriftDetector(obs_dim, lag_short=50, lag_long=250, t_skip=100, max_modes=2, ema_tau=0.05, lam_lo=12.0, lam_hi=20.0)
    env = gym.make("HalfCheetah-v4")
    for ep_i in range(3):
        obs, _ = env.reset(seed=10 + ep_i)
        traj = [obs]
        for _ in range(999):
            obs, _, term, trunc, _ = env.step(rng.uniform(-1.0, 1.0, size=6).astype(np.float32))
            traj.append(obs)
            if term or trunc:
                break
        det_hc.update_episode(np.asarray(traj, dtype=np.float32) @ q_np.T)
    env.close()
    assert det_hc.g0 == 0.0, f"False trigger on random HalfCheetah: lam0={det_hc.lam0:.2f}, g0={det_hc.g0:.3f}"
    assert det_hc.lam0 < 10.0

    # 2. Regression for v4c `vx` false trigger: 20 consecutive PURE upright episodes (ZERO random eps!)
    #    including a realistic smooth t=0..100 startup acceleration transient `vx: 0 -> 14 m/s`!
    def _make_upright_ep(seed: int, T: int = 1000) -> np.ndarray:
        r = np.random.default_rng(seed)
        t = np.arange(T, dtype=np.float64)
        ep = r.standard_normal((T, obs_dim)) * 0.25
        for j in range(obs_dim):
            freq = 0.25 + 0.07 * (j % 5)
            ep[:, j] += 0.4 * np.sin(freq * t + r.uniform(0, 2 * np.pi))
        ep[:, 1] = 0.15 * np.sin(0.35 * t + r.uniform(0, 2 * np.pi)) + 0.04 * r.standard_normal(T)
        # Smooth startup acceleration 0 -> 14 m/s over t=0..100 + slow bounded cruise oscillation!
        vx_startup = 14.0 * (1.0 - np.exp(-t / 35.0))
        ep[:, 8] = vx_startup + 1.2 * np.sin(0.4 * t) + 0.15 * r.standard_normal(T)
        ep[:, 9:] *= 3.5  # noisy fast velocities
        return ep.astype(np.float32)

    def _make_rolling_ep(seed: int, sign: float = 1.0, T: int = 1000) -> np.ndarray:
        ep = _make_upright_ep(seed, T).astype(np.float64)
        t = np.arange(T, dtype=np.float64)
        # Ballistic secular pitch drift (~15 rad/s * 0.05s = 0.75 rad/step) + correlated pitch_vel (raw[10])
        ep[:, 1] = sign * (0.75 * t + 0.2 * np.sin(0.5 * t)) + 0.05 * np.random.default_rng(seed + 99).standard_normal(T)
        ep[:, 10] = sign * 15.0 + 2.0 * np.cos(0.5 * t) + 0.5 * np.random.default_rng(seed + 199).standard_normal(T)
        return ep.astype(np.float32)

    det_base = OnlineDriftDetector(obs_dim, lag_short=50, lag_long=250, t_skip=100, max_modes=2, ema_tau=0.05, lam_lo=12.0, lam_hi=20.0)
    det_rot = OnlineDriftDetector(obs_dim, lag_short=50, lag_long=250, t_skip=100, max_modes=2, ema_tau=0.05, lam_lo=12.0, lam_hi=20.0)

    upright_eps = [_make_upright_ep(100 + i) for i in range(20)]
    for ep in upright_eps:
        det_base.update_episode(ep)
        det_rot.update_episode(ep @ q_np.T)

    assert det_base.g0 == 0.0 and det_rot.g0 == 0.0, f"False trigger on pure upright vx startup: lam0={det_base.lam0:.2f}"
    assert det_base.lam0 < 5.0
    assert np.allclose(det_rot.lambdas, det_base.lambdas, atol=1e-4, rtol=1e-5)

    # 3. Mix ONLY 1 rotated rolling episode after 20 upright episodes -> immediate lock-on & |p0 . Q e1| > 0.999!
    roll_ep = _make_rolling_ep(500, sign=1.0)
    det_base.update_episode(roll_ep)
    det_rot.update_episode(roll_ep @ q_np.T)

    assert det_base.g0 == 1.0 and det_rot.g0 == 1.0, f"Expected g0=1.0, got lam0={det_rot.lam0:.2f}, g0={det_rot.g0}"
    assert det_rot.lam0 > 20.0
    assert float(det_rot.g[1].item()) == 0.0, f"Second mode false triggered: lam1={det_rot.lambdas[1]:.2f}"
    cos_pitch = abs(float(np.dot(det_rot.P[0].numpy(), q_np[:, 1])))
    cos_vx = abs(float(np.dot(det_rot.P[0].numpy(), q_np[:, 8])))
    assert cos_pitch > 0.999, f"Expected |p0 . Q e1| > 0.999, got {cos_pitch:.6f}"
    assert cos_vx < 0.02, f"Expected |p0 . Q e_vx| < 0.02, got {cos_vx:.6f}"

    # Exact O(d) equivariance INCLUDING canonical sign (`det_rot.P == det_base.P @ Q.T`)!
    assert np.allclose(det_rot.lambdas, det_base.lambdas, atol=1e-3, rtol=1e-5)
    assert torch.allclose(det_rot.g, det_base.g, atol=1e-6)
    assert torch.allclose(det_rot.P, det_base.P @ q_f32.T, atol=1e-4)

    # 4. ObsEncoder(mode="drift_fourier") + OnlineSPDWhitener(strip_drift) exact O(d) equivariance & zero phantom drift!
    all_raw = torch.from_numpy(np.concatenate(upright_eps[-5:] + [roll_ep], axis=0))
    w_base = OnlineSPDWhitener(obs_dim, device="cpu", reg=1e-4, center=True)
    w_rot = OnlineSPDWhitener(obs_dim, device="cpu", reg=1e-4, center=True)
    # Give zca_mu a deliberate nonzero offset along pitch so any unstripped `mu * W` phantom would explode!
    w_base.init_from_samples(det_base.strip_drift(all_raw + 0.5))
    w_rot.init_from_samples(det_rot.strip_drift((all_raw + 0.5) @ q_f32.T))

    enc_base = ObsEncoder(obs_dim, mode="drift_fourier", drift_max_modes=2)
    enc_rot = ObsEncoder(obs_dim, mode="drift_fourier", drift_max_modes=2)
    assert enc_base.has_state and enc_base.uses_zca and enc_base.uses_drift and not enc_base.has_params
    enc_base.sync_zca_from_(w_base)
    enc_base.sync_drift_from_(det_base)
    enc_rot.sync_zca_from_(w_rot)
    enc_rot.sync_drift_from_(det_rot)

    x_probe = torch.randn(16, obs_dim)
    x_probe_p0 = x_probe.clone()
    x_probe_p600 = x_probe.clone()
    x_probe_p0[:, 1] = 0.0
    x_probe_p600[:, 1] = 600.0  # extreme accumulated rolling pitch!

    with torch.no_grad():
        y_base = enc_base(x_probe_p600)
        y_rot = enc_rot(x_probe_p600 @ q_f32.T)
        y_base_p0 = enc_base(x_probe_p0)

    # Exact O(d) equivariance on ZCA block + exact O(d) invariance on [g*sin, g*cos] block!
    assert torch.allclose(y_rot[:, :obs_dim], y_base[:, :obs_dim] @ q_f32.T, atol=1e-3, rtol=1e-3)
    assert torch.allclose(y_rot[:, obs_dim:], y_base[:, obs_dim:], atol=1e-3, rtol=1e-3)
    # Secular drift is stripped from ZCA block -> pitch=0 and pitch=600 (~4000x unstripped) match within <0.5!
    assert torch.allclose(y_base[:, :obs_dim], y_base_p0[:, :obs_dim], atol=0.5)
    assert float(y_base[:, :obs_dim].abs().max().item()) < 15.0

    # HostObsEncoder parity on both 1D and 2D!
    host_rot = HostObsEncoder(enc_rot)
    host_rot.refresh()
    x_rot_np = (x_probe_p600 @ q_f32.T).numpy()
    assert np.allclose(host_rot(x_rot_np), y_rot.numpy(), atol=1e-4, rtol=1e-4)
    assert np.allclose(host_rot(x_rot_np[0]), y_rot[0].numpy(), atol=1e-4, rtol=1e-4)

    # 5. Sign continuity under reversed rolling (-pitch): p0 MUST NOT flip sign!
    p0_before = det_rot.P[0].clone()
    rev_ep = _make_rolling_ep(600, sign=-1.0)
    det_rot.update_episode(rev_ep @ q_np.T)
    assert float(torch.dot(det_rot.P[0], p0_before).item()) > 0.99, "Sign flipped on reversed rolling!"

    # 6. State-dict round-trip.
    st = det_rot.state_dict_tensors()
    det_copy = OnlineDriftDetector(obs_dim, lag_short=50, lag_long=250, t_skip=100, max_modes=2)
    det_copy.load_state_dict_tensors(st)
    assert torch.allclose(det_copy.P, det_rot.P) and torch.allclose(det_copy.g, det_rot.g)

    # 7. Zero CUDA float64 kernels / bounded host RSS when fed CUDA tensors.
    if torch.cuda.is_available():
        device = torch.device("cuda")
        det_gpu_in = OnlineDriftDetector(obs_dim, lag_short=50, lag_long=250, t_skip=100, max_modes=2, ema_tau=0.05)

        def _rss_mb() -> float:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
            return 0.0

        ep_gpu = torch.from_numpy((roll_ep @ q_np.T).astype(np.float32)).to(device)
        torch.cuda.synchronize()
        rss_before = _rss_mb()
        det_gpu_in.update_episode(ep_gpu)
        stripped = det_gpu_in.strip_drift(ep_gpu)
        torch.cuda.synchronize()
        rss_delta = _rss_mb() - rss_before
        assert stripped.device.type == "cuda" and stripped.shape == ep_gpu.shape
        assert det_gpu_in.g0 == 1.0
        assert rss_delta < 40.0, f"OnlineDriftDetector CUDA input spiked host RSS by {rss_delta:.1f} MB!"


def test_zca_and_zca_fourier_exact_orthogonal_equivariance_no_symlog_crush():
    torch.manual_seed(15)
    obs_dim = 17
    q = torch.from_numpy(make_orthogonal_matrix(obs_dim, seed=77))

    # Build whitener on data with large pitch variance + normal other joints.
    raw_init = torch.randn(512, obs_dim) * 0.5
    raw_init[:, 1] = torch.randn(512) * 20.0
    w_base = OnlineSPDWhitener(obs_dim, device="cpu")
    w_rot = OnlineSPDWhitener(obs_dim, device="cpu")
    w_base.init_from_samples(raw_init)
    w_rot.init_from_samples(raw_init @ q.T)

    # Probe with extreme pitch=600 mixed across all 17 rotated coords by Q!
    x_a = torch.randn(16, obs_dim) * 0.5
    x_a[:, 1] = 600.0
    x_b = x_a.clone()
    x_b[:, 2] += 0.5  # small joint perturbation orthogonal to pitch!

    for mode in ("zca", "zca_fourier"):
        enc_base = ObsEncoder(obs_dim, mode=mode, n_fourier=32, init_seed=5)
        enc_rot = ObsEncoder(obs_dim, mode=mode, n_fourier=32, init_seed=5)
        enc_rot.load_state_dict(enc_base.state_dict())
        enc_base.sync_zca_from_(w_base)
        enc_rot.apply_orthogonal_transform_(q)
        enc_rot.sync_zca_from_(w_rot)

        with torch.no_grad():
            ya_base = enc_base(x_a)
            ya_rot = enc_rot(x_a @ q.T)
            yb_rot = enc_rot(x_b @ q.T)

        # ZCA part is O(d)-equivariant: y_zca(Q x) == y_zca(x) @ Q^T!
        assert torch.allclose(ya_rot[:, :obs_dim], ya_base[:, :obs_dim] @ q.T, atol=1e-3, rtol=1e-3)
        if mode == "zca_fourier":
            # Fourier part is O(d)-invariant: [sin, cos](Q x) == [sin, cos](x)!
            assert torch.allclose(ya_rot[:, obs_dim:], ya_base[:, obs_dim:], atol=1e-3, rtol=1e-3)

        # No symlog compression: small joint delta=0.5 stays O(1) even when pitch=600!
        delta_norm = torch.linalg.vector_norm(yb_rot[:, :obs_dim] - ya_rot[:, :obs_dim], dim=-1).mean().item()
        assert delta_norm > 0.5, f"{mode} compressed orthogonal joint signal at pitch=600: delta={delta_norm}"


def test_rotinv_fourier_exact_orthogonal_invariance_and_learning():
    torch.manual_seed(11)
    obs_dim = 17
    q_np = make_orthogonal_matrix(obs_dim, seed=99)
    assert np.allclose(q_np @ q_np.T, np.eye(obs_dim), atol=1e-5)
    q = torch.from_numpy(q_np)

    enc_base = ObsEncoder(obs_dim, mode="rotinv_fourier", lin_dim=48, n_fourier=48, init_seed=5)
    enc_rot = ObsEncoder(obs_dim, mode="rotinv_fourier", lin_dim=48, n_fourier=48, init_seed=5)
    enc_rot.load_state_dict(enc_base.state_dict())
    enc_rot.apply_orthogonal_transform_(q)

    x = torch.randn(32, obs_dim)
    x[:, 1] = torch.linspace(-500.0, 500.0, 32)
    with torch.no_grad():
        assert torch.allclose(enc_base(x), enc_rot(x @ q.T), atol=1e-4, rtol=1e-4)

    u_dir = q[:, 1]
    enc_learn = ObsEncoder(obs_dim, mode="rotinv_fourier", lin_dim=32, n_fourier=64, init_seed=7)
    head = nn.Linear(enc_learn.out_dim, 2)
    opt = torch.optim.Adam(list(enc_learn.parameters()) + list(head.parameters()), lr=3e-3)

    w_f_init = enc_learn.fourier_proj.weight.detach().clone()
    gen = torch.Generator().manual_seed(123)
    steps = 500
    for t in range(steps):
        amp = 3.0 + 37.0 * (t / steps)
        raw = torch.randn(512, obs_dim, generator=gen) * 0.5
        raw[:, 1] = (torch.rand(512, generator=gen) - 0.5) * 2.0 * amp
        x_tr = raw @ q.T
        y_tr = torch.stack([torch.sin(x_tr @ u_dir), torch.cos(x_tr @ u_dir)], dim=-1)
        opt.zero_grad()
        loss = F.mse_loss(head(enc_learn(x_tr)), y_tr)
        loss.backward()
        opt.step()

    raw_eval = torch.randn(1024, obs_dim, generator=gen) * 0.5
    raw_eval[:, 1] = (torch.rand(1024, generator=gen) - 0.5) * 80.0
    x_eval = raw_eval @ q.T
    y_eval = torch.stack([torch.sin(x_eval @ u_dir), torch.cos(x_eval @ u_dir)], dim=-1)
    with torch.no_grad():
        eval_mse = F.mse_loss(head(enc_learn(x_eval)), y_eval).item()

    assert eval_mse < 0.01, f"rotinv_fourier failed to learn rotated periodic signal: eval_mse={eval_mse:.5f}"
    assert (enc_learn.fourier_proj.weight - w_f_init).abs().max().item() > 1e-2


# ---------------------------------------------------------------------------
# 4. Networks, isotropic_init, Decoupled Ensembles, Host Mirrors, & B == K
# ---------------------------------------------------------------------------
def test_isotropic_init_and_twin_critic_v2_signature():
    torch.manual_seed(4)
    enc = Encoder(64, 6, 256, 256, isotropic_init=True)
    act = Actor(64, 6, 18, 256, 256, True, isotropic_init=True)
    crit = TwinCritic(64, 6, 18, 256, 256, isotropic_init=True)
    eact = EnsembleActor(4, 64, 6, 18, 256, 256, True, isotropic_init=True)
    ecrit = EnsembleCritic(4, 64, 6, 18, 18, 256, 256, isotropic_init=True)

    for layer, fan_in in [
        (enc.zs1, 64),
        (act.l0, 64 + 18),
        (crit.q0, 64 + 6 + 18),
        (eact.l0, 64 + 18),
        (ecrit.q0, 64 + 6 + 18),
    ]:
        assert layer.bias.abs().max().item() == 0.0
        std = layer.weight.std().item()
        expected = fan_in**-0.5
        assert abs(std - expected) / expected < 0.12

    c_v2 = TwinCritic(18, 6, 19, 256, 256)
    assert c_v2.out_dim == 19 and c_v2.want_dim == 19 and c_v2.hdim == 256
    c_uncond = TwinCritic(18, 6, 19, 64, 64, want_dim=0)
    assert c_uncond.want_dim == 0 and c_uncond.q0.in_features == 24


def test_ensemble_zero_weight_interference():
    torch.manual_seed(3)
    k, b, s_dim, a_dim, z_dim, out_dim = 6, 16, 18, 6, 32, 19
    actor = EnsembleActor(k, s_dim, a_dim, want_dim=0, zs_dim=z_dim, hdim=32, state_dependent=True)
    critic = EnsembleCritic(k, s_dim, a_dim, out_dim=out_dim, want_dim=0, zs_dim=z_dim, hdim=32)

    s = torch.randn(b, s_dim)
    zs = torch.randn(b, z_dim)
    a_in = torch.randn(b, a_dim)
    zsa = torch.randn(b, z_dim)

    mu, ls = actor(s, zs)
    (mu[2].pow(2).sum() + ls[2].pow(2).sum()).backward()
    for p in actor.parameters():
        for j in range(k):
            g = p.grad[j].abs().sum().item()
            assert (g > 0.0) if j == 2 else (g == 0.0)

    psi = critic(s, a_in, zsa, zs)
    psi[4].pow(2).sum().backward()
    for p in critic.parameters():
        for j in range(k):
            g = p.grad[2 * j : 2 * j + 2].abs().sum().item()
            assert (g > 0.0) if j == 4 else (g == 0.0)


@pytest.mark.parametrize("batch_size,want_dim", [(5, 0), (7, 0), (5, 18), (7, 18)])
def test_host_mirrors_and_gpi_parity_including_b_eq_k(batch_size, want_dim):
    torch.manual_seed(9)
    k = 5
    obs_dim, a_dim, out_dim, z_dim, hdim = 17, 6, 18, 32, 32
    obs_enc = ObsEncoder(obs_dim, mode="zca_fourier", n_fourier=16, init_seed=1)
    w_init = OnlineSPDWhitener(obs_dim, device="cpu")
    w_init.init_from_samples(torch.randn(128, obs_dim))
    obs_enc.sync_zca_from_(w_init)
    s_dim = obs_enc.out_dim
    enc = Encoder(s_dim, a_dim, zs_dim=z_dim, hdim=hdim)

    raw_x = torch.randn(batch_size, obs_dim)
    with torch.no_grad():
        st = obs_enc(raw_x)

    act = Actor(s_dim, a_dim, want_dim=out_dim, zs_dim=z_dim, hdim=hdim, state_dependent=True)
    host = HostPolicy(enc, act, obs_encoder=obs_enc)
    w_single = torch.randn(batch_size, out_dim)
    with torch.no_grad():
        mu_t, ls_t = act(st, enc.zs(st), w_single)
    mu_h, ls_h = host.call_raw(raw_x.numpy(), w_single.numpy())
    assert np.allclose(mu_t.numpy(), mu_h, atol=1e-5)
    assert np.allclose(ls_t.numpy(), ls_h, atol=1e-5)

    ens_act = EnsembleActor(k, s_dim, a_dim, want_dim=want_dim, zs_dim=z_dim, hdim=hdim, state_dependent=True)
    ens_crit = EnsembleCritic(k, s_dim, a_dim, out_dim=out_dim, want_dim=want_dim, zs_dim=z_dim, hdim=hdim)
    host_ens = HostEnsemblePolicy(enc, ens_act, obs_encoder=obs_enc)
    host_gpi = HostGPIPolicy(enc, ens_act, ens_crit, obs_encoder=obs_enc, critic_reduce="min")

    w_row = torch.randn(batch_size, want_dim) if want_dim > 0 else None
    w_row_np = w_row.numpy() if w_row is not None else None
    with torch.no_grad():
        mu_all_t, ls_all_t = ens_act(st, enc.zs(st), w_row)
    mu_all_h, ls_all_h = host_ens.act_all(raw_x.numpy(), wants=w_row_np, raw=True)
    assert np.allclose(mu_all_t.numpy(), mu_all_h, atol=1e-5)
    assert np.allclose(ls_all_t.numpy(), ls_all_h, atol=1e-5)

    target_w_2d = torch.randn(batch_size, out_dim)
    gpi_t = evaluate_policy_side_gpi(
        enc, ens_act, ens_crit, raw_x, obs_encoder=obs_enc, want=target_w_2d, critic_reduce="min",
        actor_wants=w_row, critic_wants=w_row,
    )
    best_a_h, best_k_h, all_q_h = host_gpi(
        raw_x.numpy(), target_want=target_w_2d.numpy(), actor_wants=w_row_np, critic_wants=w_row_np, raw=True
    )
    assert np.allclose(gpi_t.all_q.numpy(), all_q_h, atol=1e-4)
    assert np.array_equal(gpi_t.best_k.numpy(), best_k_h)
    assert np.allclose(gpi_t.best_action.numpy(), best_a_h, atol=1e-5)

    if want_dim > 0:
        w_kw = torch.randn(k, want_dim)
        with torch.no_grad():
            mu_3d_t, _ = ens_act(st, enc.zs(st), expand_self_wants(w_kw, batch_size))
        mu_3d_h, _ = host_ens.act_all(raw_x.numpy(), wants=expand_self_wants_np(w_kw.numpy(), batch_size), raw=True)
        assert np.allclose(mu_3d_t.numpy(), mu_3d_h, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_encoder_zs_fast_triton_parity():
    device = torch.device("cuda")
    enc = Encoder(18, 6, zs_dim=256, hdim=256).to(device).requires_grad_(False)
    enc.refresh_fast_cache_()
    for b in (32, 256, 512):
        x = torch.randn(b, 18, device=device)
        with torch.no_grad():
            assert (enc.zs(x) - enc.zs_fast(x)).abs().max().item() < 1e-2


# ---------------------------------------------------------------------------
# 5. Scalers, PerComponentTargetBounds, RadialTargetBounds, RewardOrthogonalizer
# ---------------------------------------------------------------------------
def test_stationary_feature_scaler_exact_and_freezes():
    torch.manual_seed(0)
    scaler = StationaryFeatureScaler(12, device="cpu")
    x_all = torch.randn(1000, 12) * torch.linspace(0.5, 5.0, 12) + torch.linspace(-3.0, 3.0, 12)
    r_all = torch.randn(1000) * 4.0 + 1.5
    for chunk_x, chunk_r in zip(x_all.split(137), r_all.split(137)):
        scaler.update(chunk_x, chunk_r)

    std_ref, mean_ref = torch.std_mean(x_all, dim=0)
    assert torch.allclose(scaler.mean, mean_ref, atol=1e-5)
    assert torch.allclose(scaler.std, std_ref, atol=1e-5)
    assert torch.allclose(scaler.scale, r_all.std() / std_ref, atol=1e-5)

    scaler.freeze()
    snap = (scaler.mean.clone(), scaler.scale.clone())
    scaler.update(torch.ones(500, 12) * 9999.0, torch.ones(500) * 9999.0)
    assert torch.equal(scaler.mean, snap[0]) and torch.equal(scaler.scale, snap[1])


def test_per_component_target_bounds_1d_and_2d_multiself():
    bounds = PerComponentTargetBounds(4, device="cpu")
    bounds.update(torch.tensor([[10.0, -5.0, 0.0, -100.0], [3500.0, 5.0, 2.0, -20.0]]), reduce_dims=0)
    bounds.sync()
    assert torch.allclose(bounds.clamp(torch.tensor([[5000.0, 1000.0, -50.0, 50.0]])), torch.tensor([[3500.0, 5.0, 0.0, -20.0]]))

    k, b, c, d = 4, 8, 2, 5
    b2 = PerComponentTargetBounds((k, d), device="cpu")
    b2.update(torch.randn(k, b, d), reduce_dims=1)
    b2.sync()
    clamped4 = b2.clamp(torch.randn(k, b, c, d) * 100.0)
    assert clamped4.shape == (k, b, c, d)
    assert (clamped4 <= b2.max_target.view(k, 1, 1, d) + 1e-6).all()
    assert (clamped4 >= b2.min_target.view(k, 1, 1, d) - 1e-6).all()


def test_radial_target_bounds_od_invariance_and_sync():
    torch.manual_seed(8)
    d = 10
    q = torch.from_numpy(make_orthogonal_matrix(d, seed=55))

    # Global scalar RadialTargetBounds
    rb = RadialTargetBounds(num_selves=None, device="cpu", init_bound=5.0)
    v_small = torch.randn(16, d) * 0.5  # norms < 5
    v_large = torch.randn(16, d) * 10.0  # norms > 5
    assert torch.allclose(rb.clamp(v_small), v_small, atol=1e-6)
    clamped = rb.clamp(v_large)
    assert torch.allclose(torch.linalg.vector_norm(clamped, dim=-1), torch.full((16,), 5.0), atol=1e-5)

    # Exact O(d) equivariance: clamp(v @ Q^T) == clamp(v) @ Q^T!
    assert torch.allclose(rb.clamp(v_large @ q.T), clamped @ q.T, atol=1e-5)

    # Update does not alter active max_norm until sync()!
    obs_vec = torch.randn(32, d) * 8.0
    expected_max = float(torch.linalg.vector_norm(obs_vec, dim=-1).max().item())
    rb.update(obs_vec)
    assert rb.max_norm.item() == 5.0
    rb.sync()
    assert abs(rb.max_norm.item() - max(5.0, expected_max)) < 1e-5

    # Per-self (K=4) RadialTargetBounds on 4D (K, B, C, D)
    rb_k = RadialTargetBounds(num_selves=4, device="cpu", init_bound=3.0)
    psi = torch.randn(4, 16, 2, d)
    psi[0] *= 0.2
    psi[2] *= 15.0
    rb_k.update(psi)
    rb_k.sync()
    assert rb_k.max_norm[0].item() == 3.0
    assert rb_k.max_norm[2].item() > 20.0
    out_k = rb_k.clamp(torch.randn(4, 16, 2, d) * 50.0)
    assert torch.allclose(
        torch.linalg.vector_norm(out_k, dim=-1).amax(dim=(1, 2)), rb_k.max_norm, atol=1e-4
    )
    assert torch.allclose(rb_k.clamp(psi @ q.T), rb_k.clamp(psi) @ q.T, atol=1e-4)


def test_reward_orthogonalization_orthogonality_basis_invariance_and_3d():
    torch.manual_seed(42)
    n, d = 4000, 10
    r = torch.randn(n) * 2.5 + 1.0
    phi = torch.randn(n, d)
    phi[:, 0] = 3.0 * r + 0.05 * torch.randn(n)
    phi[:, 1] = torch.randn(n) * 2.0

    phi_perp = project_orthogonal_to_reward(phi, r, ridge=0.0)
    r_c = r - r.mean()
    assert (phi_perp * r_c.unsqueeze(1)).mean(dim=0).abs().max().item() < 1e-5
    assert phi_perp[:, 0].var().item() < 0.01 * phi[:, 0].var().item()
    assert phi_perp[:, 1].var().item() > 0.95 * phi[:, 1].var().item()

    q = torch.from_numpy(make_orthogonal_matrix(d, seed=7))
    a_inv = torch.randn(d, d) + 2.0 * torch.eye(d)
    for mat in (q, a_inv):
        assert torch.allclose(
            project_orthogonal_to_reward(phi @ mat, r, ridge=1e-6),
            project_orthogonal_to_reward(phi, r, ridge=1e-6) @ mat,
            atol=1e-4,
            rtol=1e-4,
        )

    orth = RewardOrthogonalizer(d, device="cpu", ridge=1e-6, track_cov=True)
    for x_chunk, r_chunk in zip(phi.split(313), r.split(313)):
        orth.update(x_chunk, r_chunk)
    assert torch.allclose(orth.project(phi, r), project_orthogonal_to_reward(phi, r, ridge=1e-6), atol=1e-4)

    for b_test in (5, 9):
        phi3 = torch.randn(5, b_test, d)
        r1 = torch.randn(b_test)
        out1 = orth.project(phi3, r1)
        out2 = orth.project(phi3, r1.unsqueeze(1))
        assert out1.shape == (5, b_test, d) and torch.allclose(out1, out2, atol=1e-6)

    w_r = orth.reward_direction(ridge=1e-4)
    r_pred = (phi - phi.mean(0)) @ w_r + r.mean()
    assert torch.corrcoef(torch.stack([r, r_pred]))[0, 1].item() > 0.999


# ---------------------------------------------------------------------------
# 6. Exact Policy-Side GPI (including B == K)
# ---------------------------------------------------------------------------
def test_policy_side_gpi_exact_selection():
    for b in (4, 8):
        k, c, d, a_dim = 4, 2, 5, 3
        torch.manual_seed(5 + b)
        psi = torch.randn(k, b, c, d)
        actions = torch.randn(k, b, a_dim)
        res = policy_side_gpi(psi, actions, want=None, critic_reduce="min")
        assert torch.equal(res.best_k, psi[..., 0].amin(dim=-1).argmax(dim=0))

        w_bd = torch.randn(b, d)
        res_bd = policy_side_gpi(psi, actions, want=w_bd, critic_reduce="mean")
        ref_bd = (psi * w_bd[None, :, None, :]).sum(-1).mean(dim=-1)
        assert torch.allclose(res_bd.all_q, ref_bd, atol=1e-5)
        assert torch.equal(res_bd.best_k, ref_bd.argmax(dim=0))


# ---------------------------------------------------------------------------
# 7. CUDA Integration: MultiStepGraphRunner, v4 3-Snapshot Alignment, ZCA/Fourier
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_multistep_graph_runner_exact_cadence_and_target_restore():
    device = torch.device("cuda")
    p = nn.Parameter(torch.ones(4, device=device))
    target_mod = nn.Linear(4, 4).to(device).requires_grad_(False)
    target_snap = target_mod.weight.detach().clone()
    opt = torch.optim.Adam([p], lr=1e-2, fused=True)
    counts = torch.zeros(3, dtype=torch.int32, device=device)

    def critic_fn():
        counts[0] += 1
        opt.zero_grad(set_to_none=False)
        p.pow(2).sum().backward()
        opt.step()

    def full_fn():
        counts[1] += 1
        opt.zero_grad(set_to_none=False)
        p.pow(2).sum().backward()
        opt.step()

    def hard_fn():
        counts[2] += 1
        target_mod.weight.add_(p.sum())

    runner = MultiStepGraphRunner(
        critic_fn, full_fn, hard_fn, optimizers=[opt], state_tensors=[counts], target_modules=[target_mod],
        policy_freq=2, target_update_rate=50, block_steps=10,
    )
    assert counts.sum().item() == 0
    assert torch.equal(target_mod.weight, target_snap)

    for burst in (47, 53, 13, 187):
        runner.run_burst(burst)
    torch.cuda.synchronize()
    assert runner.training_steps == 300
    assert counts.tolist() == [150, 150, 6]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v4_cli_validation_guards():
    v4 = _load_v4_module()
    device = torch.device("cuda")
    with pytest.raises(ValueError, match="incompatible"):
        v4.FastSelvesAgent(17, 6, 100, v4.Args(obs_mode="sincos_pitch", obs_rotation_seed=42, compile=False), device)
    with pytest.raises(ValueError, match="only one"):
        v4.FastSelvesAgent(17, 6, 100, v4.Args(sensor=10, oracle_raw_sensor=10, compile=False), device)
    with pytest.raises(ValueError, match="out of range"):
        v4.FastSelvesAgent(17, 6, 100, v4.Args(obs_mode="raw", sensor=17, compile=False), device)
    with pytest.raises(ValueError, match="split"):
        v4.FastSelvesAgent(17, 6, 100, v4.Args(obs_mode="sincos_pitch", oracle_raw_sensor=1, compile=False), device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("obs_mode", ["rotinv_fourier", "zca_fourier", "drift_fourier"])
def test_v4_three_snapshot_alignment_across_4_hard_updates(obs_mode):
    """Verify exact shift-register alignment of obs_snap1/2/3 across 4 consecutive hard_updates."""
    v4 = _load_v4_module()
    device = torch.device("cuda")
    obs_dim, act_dim = 17, 6
    args = v4.Args(
        obs_mode=obs_mode,
        oracle_raw_sensor=10,
        compile=False,
        buffer_size=4096,
        lap_block_size=64,
        graph_block_steps=2,
        batch_size=32,
        target_update_rate=6,
        learning_starts=100,
        zs_dim=32,
        hidden_dim=32,
        lin_dim=16,
        n_fourier=16,
        fourier_lr=5e-5,
        obs_grad_clip=1.0,
        drift_lag_short=5,
        drift_lag_long=20,
        drift_t_skip=5,
        drift_lam_lo=8.0,
        drift_lam_hi=14.0,
    )
    agent = v4.FastSelvesAgent(obs_dim, act_dim, max_episode_steps=120, args=args, device=device)

    # Verify fourier_proj got its own low-LR param group (5e-5) when present, and drift_fourier has zero params!
    fourier_ids = {id(p) for p in agent.obs_encoder.fourier_parameters()}
    fourier_groups = [g for g in agent.crit_optimizer.param_groups if any(id(p) in fourier_ids for p in g["params"])]
    if obs_mode == "drift_fourier":
        assert len(fourier_groups) == 0 and not agent.obs_encoder.has_params
    else:
        assert len(fourier_groups) == 1 and fourier_groups[0]["lr"] == pytest.approx(5e-5)

    # Stage & flush warmup episode (initializes OnlineSPDWhitener for zca_fourier / drift_fourier).
    rng = np.random.default_rng(1)
    for _ in range(120):
        agent.stage(
            rng.standard_normal(obs_dim).astype(np.float32),
            rng.uniform(-1, 1, size=act_dim).astype(np.float32),
            rng.standard_normal(obs_dim).astype(np.float32),
            float(rng.standard_normal()),
            0.0,
        )
    agent.flush()

    def snap(mod):
        return [t.detach().clone() for t in mod.state_tensors_for_sync()]

    def eq_snaps(a, b):
        return all(torch.equal(x, y) for x, y in zip(a, b))

    # History O_0, O_1, O_2, O_3, O_4 right before each hard_update (target_update_rate=6).
    history = [snap(agent.obs_encoder)]  # O_0
    assert eq_snaps(snap(agent.obs_snap1), history[0])
    assert eq_snaps(snap(agent.obs_snap2), history[0])
    assert eq_snaps(snap(agent.obs_snap3), history[0])

    raw_probe = torch.randn(5, obs_dim, device=device)
    pay_w = torch.zeros(5, agent.want_dim, device=device)
    pay_w[:, 0] = 1.0

    for k in range(1, 5):
        # Run 5 steps (just before hard_update), record O_k, then step 1 more to trigger hard_update #k!
        if obs_mode in ("zca_fourier", "drift_fourier"):
            for step_i in range(40):
                st = (rng.standard_normal(obs_dim) * (1.0 + 0.5 * k)).astype(np.float32)
                if obs_mode == "drift_fourier":
                    st[1] = float(step_i * 0.8 * k)
                agent.stage(
                    st,
                    rng.uniform(-1, 1, size=act_dim).astype(np.float32),
                    st,
                    float(rng.standard_normal()),
                    0.0,
                )
            agent.flush()
        agent.train_burst(5)
        o_k = snap(agent.obs_encoder)
        # Ensure live obs_encoder actually moved since O_{k-1} so equality checks are non-trivial!
        assert not eq_snaps(o_k, history[-1])
        agent.train_burst(1)  # triggers hard_update #k on step 6*k (obs_encoder also takes step 6*k first)
        # Re-read O_k AFTER step 6*k's optimizer update (right when hard_update copied obs_encoder -> obs_snap1).
        o_k_exact = snap(agent.obs_encoder)
        history.append(o_k_exact)

        # Exact shift-register invariant at hard_update #k:
        #   obs_snap1 == O_k
        #   obs_snap2 == O_{k-1}
        #   obs_snap3 == O_{max(k-2, 0)}
        assert eq_snaps(snap(agent.obs_snap1), history[k]), f"obs_snap1 mismatch at hard_update #{k}"
        assert eq_snaps(snap(agent.obs_snap2), history[k - 1]), f"obs_snap2 mismatch at hard_update #{k}"
        assert eq_snaps(snap(agent.obs_snap3), history[max(k - 2, 0)]), f"obs_snap3 mismatch at hard_update #{k}"

        # HostPolicy MUST match GPU actor(obs_snap2(s), fixed_encoder.zs(obs_snap2(s)), pay_w) to <1e-5!
        with torch.no_grad():
            enc_s2 = agent.obs_snap2(raw_probe)
            gpu_mu, _ = agent.actor(enc_s2, agent.fixed_encoder.zs(enc_s2), pay_w)
        host_mu, _ = agent.policy.call_raw(raw_probe.cpu().numpy(), pay_w.cpu().numpy())
        assert np.allclose(gpu_mu.cpu().numpy(), host_mu, atol=1e-5)

        # Checkpoint loader MUST also match GPU exactly!
        ckpt_fn = v4.load_checkpoint_policy(agent.checkpoint_dict(global_step=agent.training_steps))
        assert np.allclose(gpu_mu.cpu().numpy(), ckpt_fn(raw_probe.cpu().numpy()), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "obs_mode,rot_seed,oracle_raw,use_compile",
    [
        ("raw", -1, 10, False),
        ("sincos_pitch", -1, 10, True),
        ("perdim_fourier", -1, 10, False),
        ("zca", 42, 10, True),
        ("zca_fourier", 42, 10, True),
        ("drift_fourier", 42, 10, True),
        ("rotinv_fourier", 42, 10, False),
    ],
)
def test_v4_agent_cuda_graph_step_target_init_and_rotated_scale_parity(obs_mode, rot_seed, oracle_raw, use_compile):
    v4 = _load_v4_module()
    device = torch.device("cuda")
    obs_dim, act_dim = 17, 6
    obs_rot = make_orthogonal_matrix(obs_dim, rot_seed) if rot_seed >= 0 else None

    class SpyWriter:
        def __init__(self):
            self.scalars = {}

        def add_scalar(self, tag, val, step):
            self.scalars[tag] = val

    writer = SpyWriter()
    args = v4.Args(
        obs_mode=obs_mode,
        obs_rotation_seed=rot_seed,
        isotropic_init=(rot_seed >= 0),
        oracle_raw_sensor=oracle_raw,
        compile=use_compile,
        buffer_size=4096,
        lap_block_size=64,
        graph_block_steps=4,
        batch_size=32,
        target_update_rate=10,
        learning_starts=100,
        zs_dim=256 if use_compile else 32,
        hidden_dim=256 if use_compile else 32,
        lin_dim=16,
        n_fourier=16,
    )
    agent = v4.FastSelvesAgent(
        obs_dim, act_dim, max_episode_steps=120, args=args, device=device, writer=writer, obs_rotation=obs_rot
    )

    for dst, src in agent._hard_updates:
        for pd, ps in zip(dst, src):
            assert torch.equal(pd, ps), "Target/fixed/snapshot drifted during CUDA graph warmup!"

    rng = np.random.default_rng(1)
    raw_states = rng.standard_normal((120, obs_dim)).astype(np.float32) * np.linspace(0.3, 5.0, obs_dim).astype(np.float32)
    rewards = rng.standard_normal(120).astype(np.float32) * 2.0 + 1.0
    for i in range(120):
        s_in = raw_states[i] @ obs_rot.T if obs_rot is not None else raw_states[i]
        ns_in = raw_states[(i + 1) % 120] @ obs_rot.T if obs_rot is not None else raw_states[(i + 1) % 120]
        a = rng.uniform(-1, 1, size=act_dim).astype(np.float32)
        agent.stage(s_in, a, ns_in, float(rewards[i]), 0.0)
    agent.flush()
    assert agent.scaler.frozen is True

    if obs_rot is not None and oracle_raw >= 0:
        assert agent.bounds.shape == (2,)
        rot_next = torch.from_numpy(raw_states @ obs_rot.T).to(device)
        oracle_1d = (rot_next @ agent.fixed_sensor_dir).unsqueeze(1)
        # Stationary unit_scale=True: psi predicts (raw - mean) / std (fixed forever),
        # while live_r_scale scales aux inside judge/targets to exact current reward_std!
        scaled_oracle = agent.oracle_scaler.transform(oracle_1d).squeeze(1).cpu().numpy()
        raw_next = raw_states[:, oracle_raw]
        expected_unit = (raw_next - raw_next.mean()) / raw_next.std(ddof=1)
        assert np.allclose(scaled_oracle, expected_unit, atol=1e-3, rtol=1e-3)
        r_scale = float(agent.live_r_scale.item())
        assert abs(r_scale - float(rewards.std(ddof=1))) < 1e-2
        expected_pay_scaled = expected_unit * r_scale
        assert np.allclose(scaled_oracle * r_scale, expected_pay_scaled, atol=1e-3, rtol=1e-3)

    w_f_before = (
        agent.obs_encoder.fourier_proj.weight.detach().clone()
        if obs_mode in ("rotinv_fourier", "zca_fourier")
        else None
    )
    agent.train_burst(20)
    assert agent.training_steps == 20
    assert torch.isfinite(agent.metrics).all()
    assert "charts/pay_max_target" in writer.scalars
    assert "charts/pay_min_target" in writer.scalars
    assert "charts/live_r_scale" in writer.scalars
    if obs_mode == "drift_fourier":
        assert "charts/drift_lam0" in writer.scalars
        assert "charts/drift_g0" in writer.scalars

    # Issue 2 regression: verify changing live_r_scale updates aux parity 1:1 while keeping pay unscaled
    # AND keeping the exact Bellman fixed point psi* = felt + gamma * psi2* invariant (zero TD residual)!
    p_pay = torch.zeros(4, agent.want_dim, device=device)
    p_pay[:, 0] = 1.0
    p_mix = torch.zeros(4, agent.want_dim, device=device)
    p_mix[:, 0] = math.cos(math.pi / 4)
    p_mix[:, 1] = math.sin(math.pi / 4)
    agent.live_r_scale.fill_(8.0)
    assert torch.allclose(agent._eff_want(p_pay), p_pay)  # pay (theta=0) untouched!
    p_mix_eff = agent._eff_want(p_mix)
    assert abs(p_mix_eff[0, 0].item() - math.cos(math.pi / 4)) < 1e-6
    assert abs(p_mix_eff[0, 1].item() - 8.0 * math.sin(math.pi / 4)) < 1e-5
    # Verify exact Bellman fixed-point invariance: p_eff . (felt + gamma*psi2) == (felt . p_eff) + gamma*(p_eff . psi2)
    felt_t = torch.randn(4, agent.want_dim, device=device)
    psi2_t = torch.randn(4, 2, agent.want_dim, device=device)
    psi_star = felt_t.unsqueeze(1) + 0.99 * psi2_t
    for r_val in (0.66, 5.0, 12.0):
        agent.live_r_scale.fill_(r_val)
        pe = agent._eff_want(p_mix)
        lhs = judge(psi_star, pe)
        rhs = (felt_t * pe).sum(dim=1, keepdim=True) + 0.99 * judge(psi2_t, pe)
        assert torch.allclose(lhs, rhs, atol=1e-4)

    if w_f_before is not None:
        assert (agent.obs_encoder.fourier_proj.weight - w_f_before).abs().max().item() > 0.0

    ckpt = agent.checkpoint_dict(global_step=20)
    policy_fn = v4.load_checkpoint_policy(ckpt)
    raw_test = rng.standard_normal((5, obs_dim)).astype(np.float32)
    a_ckpt = policy_fn(raw_test)
    obs_in = raw_test @ obs_rot.T if obs_rot is not None else raw_test
    pay_w = np.zeros((5, agent.want_dim), dtype=np.float32)
    pay_w[:, 0] = 1.0
    a_live, _ = agent.policy.call_raw(obs_in, pay_w)
    assert a_ckpt.shape == (5, act_dim)
    assert np.allclose(a_ckpt, a_live, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_drift_fourier_audit_suite_load_and_v5_v6_v7_hooks():
    """Verify `audit_suite.load_policy_bundle` loads rotated `drift_fourier` checkpoints
    (both with and without `obs_encoder_config`) with exact GPU parity, and that v5/v6/v7
    construct and flush cleanly under `--obs-mode drift_fourier`.
    """
    from benchmarks.td7_selves.audit_suite import load_policy_bundle

    v4 = _load_v4_module()
    device = torch.device("cuda")
    obs_dim, act_dim = 17, 6
    obs_rot = make_orthogonal_matrix(obs_dim, 42)
    args = v4.Args(
        obs_mode="drift_fourier",
        obs_rotation_seed=42,
        isotropic_init=True,
        oracle_raw_sensor=10,
        compile=False,
        buffer_size=2048,
        lap_block_size=64,
        graph_block_steps=2,
        batch_size=32,
        target_update_rate=4,
        learning_starts=100,
        zs_dim=32,
        hidden_dim=32,
        drift_lag_short=5,
        drift_lag_long=20,
        drift_t_skip=5,
        drift_lam_lo=8.0,
        drift_lam_hi=14.0,
    )
    agent = v4.FastSelvesAgent(obs_dim, act_dim, max_episode_steps=120, args=args, device=device, obs_rotation=obs_rot)

    rng = np.random.default_rng(5)
    for t in range(120):
        s_raw = rng.standard_normal(obs_dim).astype(np.float32) * 0.3
        s_raw[1] = 0.8 * t
        ns_raw = s_raw.copy()
        ns_raw[1] = 0.8 * (t + 1)
        agent.stage(s_raw @ obs_rot.T, rng.uniform(-1, 1, size=act_dim).astype(np.float32), ns_raw @ obs_rot.T, 1.0, 0.0)
    agent.flush()
    assert agent.drift_detector.g0 == 1.0
    agent.train_burst(8)  # pushes drift_P / drift_g / ZCA through obs_snap1 -> obs_snap2!

    ckpt = agent.checkpoint_dict(global_step=agent.training_steps)
    bundle = load_policy_bundle(ckpt, env_id="HalfCheetah-v4")
    assert bundle.obs_mode == "drift_fourier"
    assert bundle.ortho_Q is not None and np.allclose(bundle.ortho_Q, obs_rot, atol=1e-6)

    # Also test state-dict fallback inference when obs_encoder_config is stripped!
    ckpt_no_cfg = {k: v for k, v in ckpt.items() if k != "obs_encoder_config"}
    bundle_fallback = load_policy_bundle(ckpt_no_cfg, env_id="HalfCheetah-v4")
    assert bundle_fallback.obs_mode == "drift_fourier"

    raw_probe = rng.standard_normal(obs_dim).astype(np.float32)
    raw_probe[1] = 250.0
    rot_probe = raw_probe @ obs_rot.T
    with torch.no_grad():
        s_t = torch.from_numpy(rot_probe[None]).to(device)
        enc_s2 = agent.obs_snap2(s_t)
        pay_w = torch.zeros(1, agent.want_dim, device=device)
        pay_w[0, 0] = 1.0
        gpu_act = agent.actor(enc_s2, agent.fixed_encoder.zs(enc_s2), pay_w)[0][0].cpu().numpy()

    assert np.allclose(bundle.pay_policy(rot_probe), gpu_act, atol=1e-4)
    assert np.allclose(bundle_fallback.pay_policy(rot_probe), gpu_act, atol=1e-4)
    assert np.allclose(v4.load_checkpoint_policy(ckpt)(raw_probe), gpu_act, atol=1e-4)

    # Quick hook check on v5, v6, v7 with obs_mode="drift_fourier" (no compile, tiny dims).
    import sys

    for mod_name, path, extra_kw in [
        ("v5_hook", "cleanrl/td7/selves/td7_selves_v5_repel.py", {"num_selves": 2, "stat_sample_size": 128}),
        ("v6_hook", "cleanrl/td7/selves/td7_selves_v6_explore_incubate.py", {"num_niches": 1, "exp_ref_size": 32}),
        ("v7_hook", "cleanrl/td7/selves/td7_selves_v7_adaptive.py", {"num_explorers": 1}),
    ]:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        m_args = mod.Args(
            obs_mode="drift_fourier",
            compile=False,
            buffer_size=512,
            lap_block_size=64,
            graph_block_steps=2,
            batch_size=16,
            target_update_rate=4,
            learning_starts=40,
            zs_dim=32,
            hidden_dim=32,
            **extra_kw,
        )
        cls = getattr(mod, "RepelSelvesAgent", None) or getattr(mod, "ExploreIncubateAgent", None) or getattr(mod, "AdaptiveSelvesAgent")
        m_agent = cls(obs_dim, act_dim, 60, m_args, device)
        assert m_agent.drift_detector is not None and m_agent.state_dim == obs_dim + 4
        for t in range(45):
            s_raw = rng.standard_normal(obs_dim).astype(np.float32) * 0.3
            s_raw[1] = 0.8 * t
            a = rng.uniform(-1, 1, size=act_dim).astype(np.float32)
            if mod_name == "v6_hook":
                m_agent.stage(s_raw, a, s_raw, 1.0, 0.0, np.zeros(obs_dim, np.float32), 1.0, np.zeros(obs_dim, np.float32), 1.0)
            else:
                m_agent.stage(s_raw, a, s_raw, 1.0, 0.0)
        if mod_name == "v6_hook":
            m_agent.flush(owner=0, terminated=False, global_step=45)
        elif mod_name == "v5_hook":
            m_agent.flush(episode_self_idx=0)
        else:
            m_agent.flush(record_warmup_episode=True)
            m_agent.initialize_after_warmup()
        assert m_agent.obs_encoder.drift_P.shape == (2, obs_dim)
        del m_agent
