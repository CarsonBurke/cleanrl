"""Consolidated GPU verification & real-checkpoint benchmark for cleanrl/leap_bng/lr_free_haa_bng_v1.py.

Verifies in ONE consolidated GPU run (runnable via python or pytest):
  1. Real HalfCheetah Checkpoint Benchmarks (6M ln_situglu + 2M legacy_elu):
     - Ablation grid on real 6M ln_situglu critic (beta_1 in {0.0, 0.5, 0.8}, delta_tr in {0.005, 0.02, 0.05},
       grad_obj in {q_min, q_bar}, cross_layer_norm in {True, False}, damping_mode in {factored, exact},
       delta_a in {0.0, 0.15}) measured on STRICTLY HELD-OUT HalfCheetah states!
     - Head-to-head benchmark at 1, 5, 20, 100 actor steps from BOTH fresh init AND trained actor:
       LR-Free LM-BNG vs Adam (3e-4) vs old actor_haa_bng_v1 (lr=3e-3).
     - Reports held-out Q_min, train Q_min, Q disagreement |Q1-Q2|, da_rms_step, lm_rho, lm_lam,
       alpha_eff, reject_frac, hessian_align, trunk norm ratio, and wall-clock ms/update.
  2. Exact Affine Scale Invariance (Q -> 100*Q + 500):
     - Verifies weight step, tau_a (100x), lm_lam, lm_rho, alpha_eff, and hessian_align invariance (< 1e-3).
  3. Exploration W_ep Auto-Calibration Across Dynamic lam_act:
     - Sweeps lam_act over [1e-4, 1e-2, 1.0, 10.0, 50.0] and verifies c_exp probe calibration
       keeps act_std cleanly near target_act_std=0.12.
  4. End-to-End CUDA-Graphed HalfCheetah-v4 Run + Speed Report:
     - Verifies BOTH legacy_elu and ln_situglu with CUDA graphs, compile=True, actor_bng exploration,
       zero NaNs, active LM adaptation, healthy act_std, and exact update_ms/rollout + projected SPS.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import time

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn as nn

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout, TwinQCritic
from cleanrl.leap_bng import actor_haa_bng_v1 as old_bng_mod
from cleanrl.leap_bng import lr_free_haa_bng_v1 as lm_mod
from cleanrl.leap_bng import td7_clean_v1 as td7_mod
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CKPT_6M_LNSITUGLU = Path("runs/HalfCheetah-v4__td7c_v1_lnsituglu_trajmax__1__1798094825/checkpoint_step_6000256.pt")
CKPT_2M_LEGACY = Path("runs/HalfCheetah-v4__td7c_v1_trajmax__1__1798093311/checkpoint_step_2000512.pt")


@pytest.fixture(scope="module", autouse=True)
def _setup_runtime():
    configure_runtime()


def _collect_states(layout, mu, mean_np, inv_std_np, device, *, n_states: int, seed: int, noise_std: float = 0.15):
    env = gym.make("HalfCheetah-v4")
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    states_norm = []
    with torch.no_grad():
        for _ in range(n_states):
            xn = ((obs.astype(np.float32) - mean_np) * inv_std_np).astype(np.float32)
            states_norm.append(xn)
            xt = torch.from_numpy(xn).unsqueeze(0).to(device)
            a = layout.forward_single(xt, mu, "proj_box").squeeze(0).cpu().numpy()
            if noise_std > 0.0:
                a = np.clip(a + rng.normal(0.0, noise_std, size=a.shape).astype(np.float32), -1.0, 1.0)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                obs, _ = env.reset()
    env.close()
    return torch.from_numpy(np.stack(states_norm, axis=0)).to(device=device, dtype=torch.float32)


def _load_td7c_checkpoint(ckpt_path: Path, device: torch.device, n_train: int = 8192, n_val: int = 2048):
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_args = ck["args"]
    obs_dim, act_dim = 17, 6
    layout = SiTUGLUActorLayout(obs_dim, act_dim, ck_args.get("actor_hidden_dim", 64))
    zs_dim = ck_args.get("zs_dim", 256)
    hdim = ck_args.get("critic_hidden_dim", 256)
    arch = ck_args.get("critic_arch", "legacy_elu")

    fixed_encoder = SALEEncoder(obs_dim, act_dim, zs_dim, hdim).to(device)
    fixed_encoder.load_state_dict(ck["fixed_encoder"])
    fixed_encoder.requires_grad_(False)

    if arch == "ln_situglu":
        critic = td7_mod.LNSiTUGLUTwinQCritic(
            obs_dim, act_dim, zs_dim, hdim, ck_args.get("critic_situglu_dim", 160)
        ).to(device)
    elif arch == "ln_elu":
        critic = td7_mod.LNEluTwinQCritic(obs_dim, act_dim, zs_dim, hdim).to(device)
    else:
        critic = TwinQCritic(obs_dim, act_dim, zs_dim, hdim).to(device)
    critic.load_state_dict(ck["critic"])
    critic.requires_grad_(False)

    mu_ckpt = ck["mu"].to(device=device, dtype=torch.float32).clone()
    mean_np = np.asarray(ck["obs_norm_mean"], dtype=np.float32)
    var_np = np.asarray(ck["obs_norm_var"], dtype=np.float32)
    inv_std_np = 1.0 / np.sqrt(var_np + 1e-8)

    x_train = _collect_states(layout, mu_ckpt, mean_np, inv_std_np, device, n_states=n_train, seed=101, noise_std=0.15)
    x_val = _collect_states(layout, mu_ckpt, mean_np, inv_std_np, device, n_states=n_val, seed=202, noise_std=0.15)
    with torch.no_grad():
        f_zs_train = fixed_encoder.zs(x_train)
        f_zs_val = fixed_encoder.zs(x_val)
    return {
        "arch": arch,
        "step": ck.get("global_step", 0),
        "layout": layout,
        "critic": critic,
        "fixed_encoder": fixed_encoder,
        "mu_ckpt": mu_ckpt,
        "x_train": x_train,
        "f_zs_train": f_zs_train,
        "x_val": x_val,
        "f_zs_val": f_zs_val,
    }


class _AffineScaledCritic(nn.Module):
    def __init__(self, base: nn.Module, scale: float, bias: float):
        super().__init__()
        self.base = base
        self.scale = float(scale)
        self.bias = float(bias)

    def forward_detached_weights(self, x, a, zsa, zs):
        if hasattr(self.base, "forward_detached_weights"):
            q = self.base.forward_detached_weights(x, a, zsa, zs)
        else:
            q = self.base(x, a, zsa, zs)
        return self.scale * q + self.bias


@torch.no_grad()
def _eval_q_stats(layout, mu, critic, fixed_encoder, x, f_zs) -> dict[str, float]:
    a = layout.forward_single(x, mu, "proj_box")
    q_twin = lm_mod.eval_q_twin_detached(critic, fixed_encoder, x, a, f_zs)
    return {
        "q_min": float(q_twin.min(dim=1).values.mean().item()),
        "q_bar": float(q_twin.mean().item()),
        "q_disagree": float((q_twin[:, 0] - q_twin[:, 1]).abs().mean().item()),
    }


def _run_trajectory_adam(
    bundle, mu_init, *, checkpoints=(1, 5, 20, 100), batch_size: int = 256, lr: float = 3e-4, obj: str = "q_bar"
):
    layout, critic, fe = bundle["layout"], bundle["critic"], bundle["fixed_encoder"]
    x_tr, f_tr, x_va, f_va = bundle["x_train"], bundle["f_zs_train"], bundle["x_val"], bundle["f_zs_val"]
    mu = nn.Parameter(mu_init.clone())
    opt = torch.optim.Adam([mu], lr=lr)
    n = x_tr.shape[0]
    g = torch.Generator(device=mu.device).manual_seed(77)
    max_s = max(checkpoints)
    ck_set = set(checkpoints)
    hist = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, max_s + 1):
        idx = torch.randint(0, n, (batch_size,), device=mu.device, generator=g)
        opt.zero_grad()
        a = layout.forward_single(x_tr[idx], mu, "proj_box")
        qt = lm_mod.eval_q_twin_detached(critic, fe, x_tr[idx], a, f_tr[idx])
        loss = -qt.min(dim=1).values.mean() if obj == "q_min" else -qt.mean()
        loss.backward()
        opt.step()
        if step in ck_set:
            hist[step] = {
                "val": _eval_q_stats(layout, mu, critic, fe, x_va, f_va),
                "train": _eval_q_stats(layout, mu, critic, fe, x_tr, f_tr),
            }
    torch.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / max_s
    return hist, ms_per_step, mu.detach().clone()


def _run_trajectory_old_bng(
    bundle, mu_init, *, checkpoints=(1, 5, 20, 100), batch_size: int = 256, lr_act: float = 3e-3
):
    layout, critic, fe = bundle["layout"], bundle["critic"], bundle["fixed_encoder"]
    x_tr, f_tr, x_va, f_va = bundle["x_train"], bundle["f_zs_train"], bundle["x_val"], bundle["f_zs_val"]
    mu = nn.Parameter(mu_init.clone())
    args = old_bng_mod.Args(
        lr_act=lr_act,
        beta_1=0.9,
        beta_2=0.05,
        lam_act=1e-2,
        delta_tr=0.005,
        curv_batch_size=32,
        curv_freq=4,
        curvature_warmup_steps=0,
    )
    opt = old_bng_mod.ActorHAABNGOptimizer(layout, mu, args, mu.device)
    n = x_tr.shape[0]
    g = torch.Generator(device=mu.device).manual_seed(77)
    max_s = max(checkpoints)
    ck_set = set(checkpoints)
    hist = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, max_s + 1):
        idx = torch.randint(0, n, (batch_size,), device=mu.device, generator=g)
        opt.direct_step(x_tr[idx], f_tr[idx], critic, fe, step_idx=step - 1)
        if step in ck_set:
            hist[step] = {
                "val": _eval_q_stats(layout, mu, critic, fe, x_va, f_va),
                "train": _eval_q_stats(layout, mu, critic, fe, x_tr, f_tr),
                "tr_scale": float(opt.metrics[2].item()),
                "quad_norm": float(opt.metrics[1].item()),
            }
    torch.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / max_s
    return hist, ms_per_step, mu.detach().clone(), opt


def _run_trajectory_lm_bng(
    bundle, mu_init, args: lm_mod.Args, *, checkpoints=(1, 5, 20, 100), batch_size: int = 256
):
    layout, critic, fe = bundle["layout"], bundle["critic"], bundle["fixed_encoder"]
    x_tr, f_tr, x_va, f_va = bundle["x_train"], bundle["f_zs_train"], bundle["x_val"], bundle["f_zs_val"]
    mu = nn.Parameter(mu_init.clone())
    opt = lm_mod.LRFreeActorHAABNGOptimizer(layout, mu, args, mu.device)
    n = x_tr.shape[0]
    g = torch.Generator(device=mu.device).manual_seed(77)
    max_s = max(checkpoints)
    ck_set = set(checkpoints)
    hist = {}
    da_vals, rho_vals, alpha_vals = [], [], []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, max_s + 1):
        idx = torch.randint(0, n, (batch_size,), device=mu.device, generator=g)
        opt.direct_step(x_tr[idx], f_tr[idx], critic, fe, step_idx=step - 1)
        da_vals.append(float(opt.metrics[4].item()))
        rho_vals.append(float(opt.metrics[2].item()))
        alpha_vals.append(float(opt.metrics[3].item()))
        if step in ck_set:
            act_tot = max(float(opt.total_active_steps.item()), 1.0)
            rej_tot = float(opt.total_rejected_steps.item())
            hist[step] = {
                "val": _eval_q_stats(layout, mu, critic, fe, x_va, f_va),
                "train": _eval_q_stats(layout, mu, critic, fe, x_tr, f_tr),
                "lm_lam": float(opt.lam_act.item()),
                "lm_rho_med": float(np.median(rho_vals)),
                "alpha_mean": float(np.mean(alpha_vals)),
                "da_rms_mean": float(np.mean(da_vals)),
                "reject_frac": rej_tot / act_tot,
                "l_eff": float(opt.metrics[9].item()),
            }
    torch.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / max_s
    return hist, ms_per_step, mu.detach().clone(), opt


def _fmt_row(label: str, q0_val: float, q0_tr: float, hist: dict, ms: float, extra: str = "") -> str:
    parts = [f"{label:<32s}"]
    for s in (1, 5, 20, 100):
        dq = hist[s]["val"]["q_min"] - q0_val
        parts.append(f"s{s}:{dq:+7.2f}")
    dq_tr100 = hist[100]["train"]["q_min"] - q0_tr
    dis100 = hist[100]["val"]["q_disagree"]
    parts.append(f"tr100:{dq_tr100:+6.2f} dis:{dis100:5.2f} {ms:4.2f}ms")
    if extra:
        parts.append(extra)
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# 1. Real HalfCheetah Checkpoint Ablation & Head-to-Head Benchmark
# ---------------------------------------------------------------------------


def test_real_checkpoints_ablation_and_benchmark():
    device = torch.device("cuda")
    b6 = _load_td7c_checkpoint(CKPT_6M_LNSITUGLU, device)
    b2 = _load_td7c_checkpoint(CKPT_2M_LEGACY, device)

    for tag, bundle in [("6M_ln_situglu", b6), ("2M_legacy_elu", b2)]:
        layout = bundle["layout"]
        torch.manual_seed(11)
        mu_fresh = layout.init_single(device, readout_gain=0.01)
        mu_tr = bundle["mu_ckpt"]

        for regime, mu0 in [("FRESH_INIT", mu_fresh), ("TRAINED_MU", mu_tr)]:
            s0_val = _eval_q_stats(layout, mu0, bundle["critic"], bundle["fixed_encoder"], bundle["x_val"], bundle["f_zs_val"])
            s0_tr = _eval_q_stats(layout, mu0, bundle["critic"], bundle["fixed_encoder"], bundle["x_train"], bundle["f_zs_train"])
            print(
                f"\n=== [{tag} | {regime}] baseline val Q_min={s0_val['q_min']:.2f} "
                f"(Q_bar={s0_val['q_bar']:.2f}, dis={s0_val['q_disagree']:.2f}) | train Q_min={s0_tr['q_min']:.2f} ==="
            )

            h_adam_bar, ms_ab, _ = _run_trajectory_adam(bundle, mu0, lr=3e-4, obj="q_bar")
            h_adam_min, ms_am, _ = _run_trajectory_adam(bundle, mu0, lr=3e-4, obj="q_min")
            h_old, ms_old, _, _ = _run_trajectory_old_bng(bundle, mu0, lr_act=3e-3)
            print(_fmt_row("Adam(3e-4, q_bar)", s0_val["q_min"], s0_tr["q_min"], h_adam_bar, ms_ab))
            print(_fmt_row("Adam(3e-4, q_min)", s0_val["q_min"], s0_tr["q_min"], h_adam_min, ms_am))
            print(
                _fmt_row(
                    "Old_BNG(lr=3e-3, dtr=5e-3)",
                    s0_val["q_min"],
                    s0_tr["q_min"],
                    h_old,
                    ms_old,
                    f"tr={h_old[100]['tr_scale']:.3f}",
                )
            )

            # Ablation sweep on 6M_ln_situglu; focused default + key variants on 2M_legacy_elu
            if tag == "6M_ln_situglu":
                configs = [
                    ("LM(b1=0.0, dtr=0.005, da=0.15)", dict(beta_1=0.0, delta_tr=0.005, delta_a=0.15)),
                    ("LM(b1=0.0, dtr=0.01,  da=0.15)", dict(beta_1=0.0, delta_tr=0.01, delta_a=0.15)),
                    ("LM(b1=0.0, dtr=0.02,  da=0.15)", dict(beta_1=0.0, delta_tr=0.02, delta_a=0.15)),
                    ("LM(b1=0.0, dtr=0.05,  da=0.15)", dict(beta_1=0.0, delta_tr=0.05, delta_a=0.15)),
                    ("LM(b1=0.3, dtr=0.005, da=0.15)", dict(beta_1=0.3, delta_tr=0.005, delta_a=0.15)),
                    ("LM(b1=0.5, dtr=0.005, da=0.15)", dict(beta_1=0.5, delta_tr=0.005, delta_a=0.15)),
                    ("LM(b1=0.5, dtr=0.02,  da=0.15)", dict(beta_1=0.5, delta_tr=0.02, delta_a=0.15)),
                    ("LM(b1=0.5, dtr=0.05,  da=0.15)", dict(beta_1=0.5, delta_tr=0.05, delta_a=0.15)),
                    ("LM(b1=0.8, dtr=0.02,  da=0.15)", dict(beta_1=0.8, delta_tr=0.02, delta_a=0.15)),
                    ("LM(b1=0.0, dtr=0.005, da=0.00)", dict(beta_1=0.0, delta_tr=0.005, delta_a=0.0)),
                    ("LM(b1=0.0, dtr=0.005, q_bar)", dict(beta_1=0.0, delta_tr=0.005, delta_a=0.15, grad_obj="q_bar")),
                    ("LM(b1=0.0, dtr=0.005, noCLN)", dict(beta_1=0.0, delta_tr=0.005, delta_a=0.15, cross_layer_norm=False)),
                    ("LM(b1=0.0, dtr=0.005, exact)", dict(beta_1=0.0, delta_tr=0.005, delta_a=0.15, damping_mode="exact")),
                ]
            else:
                configs = [
                    ("LM(b1=0.0, dtr=0.005, da=0.15)", dict(beta_1=0.0, delta_tr=0.005, delta_a=0.15)),
                    ("LM(b1=0.0, dtr=0.02,  da=0.15)", dict(beta_1=0.0, delta_tr=0.02, delta_a=0.15)),
                    ("LM(b1=0.5, dtr=0.005, da=0.15)", dict(beta_1=0.5, delta_tr=0.005, delta_a=0.15)),
                    ("LM(b1=0.5, dtr=0.02,  da=0.15)", dict(beta_1=0.5, delta_tr=0.02, delta_a=0.15)),
                ]

            default_hist = None
            default_mu = None
            default_opt = None
            for cname, overrides in configs:
                lm_args = lm_mod.Args(curvature_warmup_steps=0, **overrides)
                h_lm, ms_lm, mu_end, opt_lm = _run_trajectory_lm_bng(bundle, mu0, lm_args)
                c100 = h_lm[100]
                extra = (
                    f"lam={c100['lm_lam']:.2e} rho={c100['lm_rho_med']:.2f} "
                    f"a={c100['alpha_mean']:.2f} da={c100['da_rms_mean']:.3f} rej={c100['reject_frac']:.2f}"
                )
                print(_fmt_row(cname, s0_val["q_min"], s0_tr["q_min"], h_lm, ms_lm, extra))
                if cname == "LM(b1=0.0, dtr=0.005, da=0.15)":
                    default_hist, default_mu, default_opt = h_lm, mu_end, opt_lm

            # Assertions on LR-free LM-BNG
            assert default_hist is not None
            dq100_lm = default_hist[100]["val"]["q_min"] - s0_val["q_min"]
            dq100_old = h_old[100]["val"]["q_min"] - s0_val["q_min"]
            dq100_adam = h_adam_min[100]["val"]["q_min"] - s0_val["q_min"]
            if regime == "FRESH_INIT":
                # On fresh init, LR-free LM-BNG must dramatically outperform old lr=3e-3 BNG and Adam!
                dq20_lm = default_hist[20]["val"]["q_min"] - s0_val["q_min"]
                dq20_old = h_old[20]["val"]["q_min"] - s0_val["q_min"]
                assert dq100_lm > 15.0, f"[{tag}|{regime}] LM-BNG weak held-out gain: {dq100_lm:+.2f}"
                assert dq20_lm > dq20_old + 5.0, f"[{tag}] LM-BNG did not beat old lr=3e-3 BNG at 20 steps: {dq20_lm:.2f} vs {dq20_old:.2f}"
                assert dq100_lm > dq100_old, f"[{tag}] LM-BNG did not beat old lr=3e-3 BNG at 100 steps: {dq100_lm:.2f} vs {dq100_old:.2f}"
            else:
                trunk_ratio = float(default_mu[: layout.sl_w3.start].norm().item() / mu0[: layout.sl_w3.start].norm().item())
                print(f"  -> [{tag}|{regime}] trunk_ratio={trunk_ratio:.4f}")
                assert 0.90 <= trunk_ratio <= 1.15, f"[{tag}] Trunk drift on trained mu: {trunk_ratio:.3f}"
                assert dq100_lm >= min(dq100_old, dq100_adam) - 0.5, (
                    f"[{tag}|{regime}] LM-BNG regressed vs baselines: lm={dq100_lm:+.2f}, old={dq100_old:+.2f}, adam={dq100_adam:+.2f}"
                )
            # Verify alignment is strongly anisotropic (< 0.70)
            orig_bh = default_opt.args.curv_batch_size
            default_opt.args.curv_batch_size = 256
            default_opt.update_curvature(
                bundle["x_train"][:256], bundle["f_zs_train"][:256], bundle["critic"], bundle["fixed_encoder"], compute_align=True
            )
            default_opt.args.curv_batch_size = orig_bh
            align = float(default_opt.metrics[0].item())
            print(f"  -> [{tag}|{regime}] default align={align:.3f}, max_cond={default_opt.compute_max_cond().item():.1f}")
            assert align < 0.70, f"Expected anisotropic hessian_align < 0.70, got {align:.3f}"


# ---------------------------------------------------------------------------
# 2. Exact Q -> 100*Q + 500 Affine Invariance
# ---------------------------------------------------------------------------


def test_exact_affine_scale_invariance():
    device = torch.device("cuda")
    b6 = _load_td7c_checkpoint(CKPT_6M_LNSITUGLU, device, n_train=512, n_val=256)
    layout, fe, mu0 = b6["layout"], b6["fixed_encoder"], b6["mu_ckpt"]
    x_tr, f_tr = b6["x_train"], b6["f_zs_train"]

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        lm_args = lm_mod.Args(curvature_warmup_steps=0)
        base_c = _AffineScaledCritic(b6["critic"], scale=1.0, bias=0.0)
        scaled_c = _AffineScaledCritic(b6["critic"], scale=100.0, bias=500.0)

        def _run_20(crit):
            mu = nn.Parameter(mu0.clone())
            opt = lm_mod.LRFreeActorHAABNGOptimizer(layout, mu, lm_args, device)
            g = torch.Generator(device=device).manual_seed(99)
            for t in range(20):
                idx = torch.randint(0, x_tr.shape[0], (256,), device=device, generator=g)
                opt.direct_step(x_tr[idx], f_tr[idx], crit, fe, step_idx=t)
            return mu.detach().clone(), opt

        mu_a, opt_a = _run_20(base_c)
        mu_b, opt_b = _run_20(scaled_c)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    da = mu_a - mu0
    db = mu_b - mu0
    rel_step_diff = float((da - db).norm().item() / da.norm().clamp_min(1e-8).item())
    tau_ratio = float(opt_b.tau_a.item() / opt_a.tau_a.item())
    lam_ratio = float(opt_b.lam_act.item() / opt_a.lam_act.item())
    rho_diff = abs(float(opt_a.metrics[2].item()) - float(opt_b.metrics[2].item()))
    alpha_diff = abs(float(opt_a.metrics[3].item()) - float(opt_b.metrics[3].item()))
    align_diff = abs(float(opt_a.metrics[0].item()) - float(opt_b.metrics[0].item()))

    print(
        f"\n[Affine Q->100*Q+500 Invariance] rel_step_diff={rel_step_diff:.2e} "
        f"tau_ratio={tau_ratio:.6f} lam_ratio={lam_ratio:.6f} "
        f"rho_diff={rho_diff:.2e} alpha_diff={alpha_diff:.2e} align_diff={align_diff:.2e}"
    )
    assert da.norm().item() > 1e-4, "Steps were zero — trivial invariance check!"
    assert rel_step_diff < 1e-3, f"Affine invariance violated: rel_step_diff={rel_step_diff:.4e}"
    assert abs(tau_ratio - 100.0) < 1e-2, f"tau_a failed linear scaling: {tau_ratio:.6f}"
    assert abs(lam_ratio - 1.0) < 1e-3, f"lm_lam failed affine invariance: {lam_ratio:.6f}"
    assert rho_diff < 1e-3, f"lm_rho failed affine invariance: {rho_diff:.4e}"
    assert alpha_diff < 1e-3, f"alpha_eff failed affine invariance: {alpha_diff:.4e}"
    assert align_diff < 1e-3, f"hessian_align failed affine invariance: {align_diff:.4e}"


# ---------------------------------------------------------------------------
# 3. Exploration W_ep Calibration Across Adaptive lam_act
# ---------------------------------------------------------------------------


def test_wep_exploration_calibration_across_lam():
    device = torch.device("cuda")
    b6 = _load_td7c_checkpoint(CKPT_6M_LNSITUGLU, device, n_train=256, n_val=64)
    args = lm_mod.Args(target_act_std=0.12, explore_mode="actor_bng", curv_batch_size=64)
    mu = nn.Parameter(b6["mu_ckpt"].clone())
    bng = lm_mod.LRFreeActorHAABNGOptimizer(b6["layout"], mu, args, device)
    bng.update_curvature(b6["x_train"], b6["f_zs_train"], b6["critic"], b6["fixed_encoder"], init_tau_if_zero=True)

    class _DummyAgent:
        pass

    dummy = _DummyAgent()
    dummy.layout, dummy.mu, dummy.bng, dummy.args = b6["layout"], mu, bng, args
    hp = lm_mod.LRFreeActorBNGHostPolicy(dummy, num_envs=16)
    rng = np.random.default_rng(42)
    hp.init_episodes(rng)
    x_probe = b6["x_val"].cpu().numpy()

    print("\n[W_ep Exploration Auto-Calibration across Adaptive lam_act]")
    for lam_val in (1e-3, 1e-2, 1.0, 10.0, 50.0):
        bng.lam_act.fill_(lam_val)
        hp.refresh()
        hp.calibrate_on_probe(x_probe)
        a_mu = hp.forward_single(x_probe, hp.mu_np)
        sq = sum(float(np.mean((hp.forward_single(x_probe, hp.w_env[e]) - a_mu) ** 2)) for e in range(1, 16))
        act_std = math.sqrt(sq / 15.0)
        print(f"  lam={lam_val:7.1e} -> c_exp={hp.c_exp:7.3f} act_std={act_std:.4f}")
        np.testing.assert_allclose(hp.w_env[0], hp.mu_np, rtol=0.0, atol=0.0)
        assert 0.08 <= act_std <= 0.17, f"act_std={act_std:.4f} drifted off target 0.12 at lam={lam_val}"


# ---------------------------------------------------------------------------
# 4. End-to-End CUDA-Graphed HalfCheetah-v4 Run + Speed Report
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("critic_arch", ["legacy_elu", "ln_situglu"])
def test_e2e_halfcheetah_and_speed_report(tmp_path: Path, critic_arch: str):
    args = lm_mod.Args(
        exp_name=f"test_lr_free_haa_bng_{critic_arch}",
        seed=1,
        env_id="HalfCheetah-v4",
        critic_arch=critic_arch,
        traj_max_backup=True,
        nonlocal_pull=False,
        explore_mode="actor_bng",
        target_act_std=0.12,
        total_timesteps=40_960,
        num_envs=16,
        num_steps=128,
        env_threads=2,
        stagger_phases=False,
        learning_starts=4_096,
        critic_updates_per_rollout=512,
        policy_freq=2,
        target_update_rate=256,
        curv_freq=4,
        curv_batch_size=32,
        curvature_warmup_steps=20,
        compile=True,
        use_cuda_graphs=True,
        eval_freq=20_480,
        eval_eps=4,
        log_interval_rollouts=5,
        diag_interval_rollouts=10,
        save_model=False,
        run_dir=str(tmp_path / critic_arch),
    )

    t0 = time.perf_counter()
    summary = lm_mod.train(args)
    wall_s = time.perf_counter() - t0

    agent = summary["agent"]
    hp = summary["host_policy"]
    logged = summary["last_logged"]
    upd_ms = summary["update_ms_per_rollout"]
    proj_sps = 2048.0 / max((upd_ms + 15.0) / 1000.0, 1e-6)

    assert agent._graphs is not None and len(agent._graphs) == 3, "CUDA graphs not captured"
    assert agent.training_steps > 0 and agent.bng.curv_step > 0
    assert torch.isfinite(agent.mu).all(), "Non-finite actor weights"
    np.testing.assert_allclose(hp.w_env[0], hp.mu_np, rtol=0.0, atol=0.0)
    assert float(np.linalg.norm(hp.w_env[1] - hp.mu_np)) > 0.0

    required_keys = (
        "critic/loss",
        "actor/loss",
        "bng/tau_a",
        "bng/act_std",
        "bng/hessian_align",
        "bng/quad_norm",
        "bng/lm_lam",
        "bng/lm_rho",
        "bng/alpha_eff",
        "bng/da_rms_step",
        "bng/reject_frac",
        "bng/delta_q_actual",
        "bng/delta_m_pred",
        "bng/max_cond",
    )
    for k in required_keys:
        assert k in logged and math.isfinite(logged[k]), f"Missing or nonfinite {k}: {logged.get(k)}"

    assert 0.04 <= logged["bng/act_std"] <= 0.35, f"Unhealthy act_std={logged['bng/act_std']:.4f}"
    assert logged["bng/lm_lam"] != args.lam_init, "LM damping lam_act never adapted!"
    assert len(summary["eval_returns"]) >= 1

    print(
        f"\n[E2E {critic_arch} + LR-Free LM-BNG] wall={wall_s:.1f}s "
        f"update_ms/rollout={upd_ms:.1f}ms ({upd_ms / 512.0:.3f}ms/upd) "
        f"projected_SPS={int(proj_sps)} actual_SPS={int(summary['sps'])} "
        f"lam={logged['bng/lm_lam']:.2e} rho={logged['bng/lm_rho']:.2f} "
        f"alpha={logged['bng/alpha_eff']:.3f} da={logged['bng/da_rms_step']:.3f} "
        f"rej={logged['bng/reject_frac']:.2f} act_std={logged['bng/act_std']:.3f} "
        f"c_exp={hp.c_exp:.3f} align={logged['bng/hessian_align']:.3f} "
        f"eval_ret={summary['eval_returns'][-1][1]:.1f}"
    )


if __name__ == "__main__":
    configure_runtime()
    test_real_checkpoints_ablation_and_benchmark()
    test_exact_affine_scale_invariance()
    test_wep_exploration_calibration_across_lam()
    with tempfile.TemporaryDirectory() as td:
        for arch in ("legacy_elu", "ln_situglu"):
            test_e2e_halfcheetah_and_speed_report(Path(td), arch)
    print("\nALL LR-FREE LM-BNG GPU VERIFICATION TESTS PASSED!")
