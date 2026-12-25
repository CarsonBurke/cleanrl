"""5-Gate GPU Falsification Suite + E2E CUDA-Graphed Check for Rung 3A: ktd_readout_v1.

Run via mlq on CUDA:
  mlq submit --name test_ktd_readout_v1 --time-limit 15m --vram 3G --cpus 2 --memory 6G \
    --cwd /home/marvin/Documents/repositories/cleanrl -- \
    .venv/bin/python -u tests/test_ktd_readout_v1.py
"""

from __future__ import annotations

import copy
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout
from cleanrl.leap_bng.actor_haa_bng_v1 import eval_q_bar_detached
from cleanrl.leap_bng.ktd_readout_v1 import (
    Args,
    KTDPreRMSNormCritic,
    KTDReadoutCriticOptimizer,
    compute_ift_thompson_delta,
    inspect_ktd_critic_health,
    train,
)
from cleanrl.leap_bng.pre_ln_situglu_v1 import FastActorHAABNGOptimizer
from cleanrl.leap_bng.td7_clean_v1 import LNSiTUGLUTwinQCritic
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

CKPT_DIR = Path("runs/HalfCheetah-v4__td7c_v1_lnsituglu_trajmax__1__1798094825")
CKPT_2M = CKPT_DIR / "checkpoint_step_2000512.pt"
CKPT_6M = CKPT_DIR / "checkpoint_step_6000256.pt"


def _spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.reshape(-1).double()
    y = y.reshape(-1).double()
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = (rx.square().sum() * ry.square().sum()).sqrt().clamp_min(1e-12)
    return float((rx * ry).sum() / denom)


def _eff_rank(H: torch.Tensor) -> float:
    Hc = H - H.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Hc.float())
    p = s.square()
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum()
    return float(torch.exp(ent).item())


def _r2(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.reshape(-1).double()
    target = target.reshape(-1).double()
    ss_res = (pred - target).square().sum()
    ss_tot = (target - target.mean()).square().sum().clamp_min(1e-12)
    return float(1.0 - ss_res / ss_tot)


def _load_ckpt(path: Path, device: torch.device) -> dict:
    ck = torch.load(path, map_location=device, weights_only=False)
    obs_dim, act_dim = 17, 6
    layout = SiTUGLUActorLayout(obs_dim, act_dim, hidden_dim=int(ck["args"]["actor_hidden_dim"]))
    mu = ck["mu"].to(device=device, dtype=torch.float32)
    enc = SALEEncoder(obs_dim, act_dim, int(ck["args"]["zs_dim"]), int(ck["args"]["critic_hidden_dim"])).to(device)
    enc.load_state_dict(ck["fixed_encoder"])
    enc.eval()
    ref_critic = LNSiTUGLUTwinQCritic(
        obs_dim, act_dim, int(ck["args"]["zs_dim"]), int(ck["args"]["critic_hidden_dim"]),
        int(ck["args"]["critic_situglu_dim"]),
    ).to(device)
    ref_critic.load_state_dict(ck["critic"])
    ref_critic.eval()
    mean = np.asarray(ck["obs_norm_mean"], dtype=np.float32)
    inv_std = 1.0 / np.sqrt(np.maximum(np.asarray(ck["obs_norm_var"], dtype=np.float32), 1e-8) + 1e-8)
    return {
        "layout": layout, "mu": mu, "encoder": enc, "ref_critic": ref_critic,
        "obs_mean": mean, "obs_inv_std": inv_std, "args": ck["args"],
    }


@torch.no_grad()
def collect_mc_dataset(
    ck: dict,
    device: torch.device,
    *,
    num_envs: int = 16,
    horizon: int = 800,
    keep_steps: int = 400,
    noise_std: float = 0.0,
    gamma: float = 0.99,
    seed: int = 101,
) -> dict[str, torch.Tensor]:
    """Collect real HalfCheetah-v4 rollouts with exact discounted MC returns Y_true."""
    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs, num_threads=2)
    rng = np.random.default_rng(seed)
    layout, mu = ck["layout"], ck["mu"]
    mean, inv_std = ck["obs_mean"], ck["obs_inv_std"]
    obs, _ = envs.reset(seed=seed)

    xs = np.zeros((horizon, num_envs, 17), dtype=np.float32)
    xns = np.zeros((horizon, num_envs, 17), dtype=np.float32)
    acts = np.zeros((horizon, num_envs, 6), dtype=np.float32)
    rews = np.zeros((horizon, num_envs), dtype=np.float32)
    nds = np.zeros((horizon, num_envs), dtype=np.float32)
    ep_rets = np.zeros(num_envs, dtype=np.float64)

    for t in range(horizon):
        x_norm = (obs.astype(np.float32) - mean) * inv_std
        x_t = torch.from_numpy(x_norm).to(device)
        a_mu = layout.forward_single(x_t, mu, "proj_box").cpu().numpy()
        if noise_std > 0.0:
            scales = np.linspace(0.0, noise_std, num_envs, dtype=np.float32)[:, None]
            a_np = np.clip(a_mu + scales * rng.standard_normal(a_mu.shape).astype(np.float32), -1.0, 1.0)
        else:
            a_np = a_mu
        nxt_obs, r, term, trunc, _ = envs.step(a_np)
        xs[t] = x_norm
        xns[t] = (nxt_obs.astype(np.float32) - mean) * inv_std
        acts[t] = a_np
        rews[t] = r.astype(np.float32)
        nds[t] = (1.0 - term.astype(np.float32))
        ep_rets += r
        obs = nxt_obs
    envs.close()

    x_tail = torch.from_numpy(xns[-1]).to(device)
    a_tail = layout.forward_single(x_tail, mu, "proj_box")
    zs_tail = ck["encoder"].zs(x_tail)
    zsa_tail = ck["encoder"].zsa(zs_tail, a_tail)
    q_tail = ck["ref_critic"](x_tail, a_tail, zsa_tail, zs_tail).mean(dim=1).cpu().numpy()

    y_mc = np.zeros((horizon, num_envs), dtype=np.float32)
    ret = q_tail.copy()
    for t in range(horizon - 1, -1, -1):
        ret = rews[t] + gamma * nds[t] * ret
        y_mc[t] = ret

    x_t = torch.from_numpy(xs[:keep_steps].reshape(-1, 17)).to(device)
    xn_t = torch.from_numpy(xns[:keep_steps].reshape(-1, 17)).to(device)
    a_t = torch.from_numpy(acts[:keep_steps].reshape(-1, 6)).to(device)
    r_t = torch.from_numpy(rews[:keep_steps].reshape(-1)).to(device)
    nd_t = torch.from_numpy(nds[:keep_steps].reshape(-1)).to(device)
    y_t = torch.from_numpy(y_mc[:keep_steps].reshape(-1)).to(device)
    an_t = layout.forward_single(xn_t, mu, "proj_box")
    zs_t = ck["encoder"].zs(x_t)
    zsa_t = ck["encoder"].zsa(zs_t, a_t)
    zsn_t = ck["encoder"].zs(xn_t)
    zsan_t = ck["encoder"].zsa(zsn_t, an_t)
    return {
        "x": x_t, "a": a_t, "x_next": xn_t, "a_next": an_t, "r": r_t, "nd": nd_t,
        "y_true": y_t, "zs": zs_t, "zsa": zsa_t, "zs_next": zsn_t, "zsa_next": zsan_t,
        "mean_ep_ret": float(ep_rets.mean() * (1000.0 / horizon)),
    }


@torch.no_grad()
def collect_impulse_mc_dataset(
    ck: dict,
    device: torch.device,
    *,
    num_chunks: int = 12,
    num_envs: int = 16,
    warmup_steps: int = 120,
    eval_horizon: int = 450,
    max_noise: float = 0.50,
    gamma: float = 0.99,
    seed: int = 250,
) -> dict[str, torch.Tensor]:
    """Exact ground-truth Q^{pi}(s, a_pert): 1 perturbed action at t=warmup_steps, then pure pi thereafter."""
    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs, num_threads=2)
    rng = np.random.default_rng(seed)
    layout, mu = ck["layout"], ck["mu"]
    mean, inv_std = ck["obs_mean"], ck["obs_inv_std"]
    scales = np.linspace(0.0, max_noise, num_envs, dtype=np.float32)[:, None]

    xs_all, acts_all, ys_all = [], [], []
    for c_idx in range(num_chunks):
        obs, _ = envs.reset(seed=seed + c_idx * 31)
        for _ in range(warmup_steps + int(rng.integers(0, 80))):
            x_t = torch.from_numpy((obs.astype(np.float32) - mean) * inv_std).to(device)
            a_np = layout.forward_single(x_t, mu, "proj_box").cpu().numpy()
            obs, _, _, _, _ = envs.step(a_np)

        x0 = (obs.astype(np.float32) - mean) * inv_std
        a_mu = layout.forward_single(torch.from_numpy(x0).to(device), mu, "proj_box").cpu().numpy()
        a0 = np.clip(a_mu + scales * rng.standard_normal(a_mu.shape).astype(np.float32), -1.0, 1.0)
        obs, r0, term0, _, _ = envs.step(a0)
        ret = r0.astype(np.float64)
        disc = gamma * (1.0 - term0.astype(np.float64))

        for _ in range(eval_horizon):
            x_t = torch.from_numpy((obs.astype(np.float32) - mean) * inv_std).to(device)
            a_np = layout.forward_single(x_t, mu, "proj_box").cpu().numpy()
            obs, r, term, _, _ = envs.step(a_np)
            ret += disc * r.astype(np.float64)
            disc *= gamma * (1.0 - term.astype(np.float64))

        x_tail = torch.from_numpy((obs.astype(np.float32) - mean) * inv_std).to(device)
        a_tail = layout.forward_single(x_tail, mu, "proj_box")
        zs_tail = ck["encoder"].zs(x_tail)
        q_tail = ck["ref_critic"](x_tail, a_tail, ck["encoder"].zsa(zs_tail, a_tail), zs_tail).mean(dim=1).cpu().numpy()
        ret += disc * q_tail

        xs_all.append(x0)
        acts_all.append(a0)
        ys_all.append(ret.astype(np.float32))
    envs.close()

    x_t = torch.from_numpy(np.concatenate(xs_all, axis=0)).to(device)
    a_t = torch.from_numpy(np.concatenate(acts_all, axis=0)).to(device)
    y_t = torch.from_numpy(np.concatenate(ys_all, axis=0)).to(device)
    zs_t = ck["encoder"].zs(x_t)
    zsa_t = ck["encoder"].zsa(zs_t, a_t)
    return {"x": x_t, "a": a_t, "y_true": y_t, "zs": zs_t, "zsa": zsa_t}


def _sample_batch(ds: dict[str, torch.Tensor], B: int, gen: torch.Generator) -> tuple:
    N = ds["x"].shape[0]
    idx = torch.randint(0, N, (B,), device=ds["x"].device, generator=gen)
    return (
        ds["x"][idx], ds["a"][idx], ds["zsa"][idx], ds["zs"][idx],
        ds["r"][idx], ds["nd"][idx],
        ds["x_next"][idx], ds["a_next"][idx], ds["zsa_next"][idx], ds["zs_next"][idx],
        ds["y_true"][idx],
    )


def _grad_a_cos(
    critic: KTDPreRMSNormCritic, ref_critic: LNSiTUGLUTwinQCritic, encoder: SALEEncoder,
    x: torch.Tensor, a: torch.Tensor, zs: torch.Tensor,
) -> float:
    a1 = a.detach().clone().requires_grad_(True)
    q1 = eval_q_bar_detached(critic, encoder, x, a1, zs)
    (g1,) = torch.autograd.grad(q1.sum(), (a1,))
    a2 = a.detach().clone().requires_grad_(True)
    q2 = eval_q_bar_detached(ref_critic, encoder, x, a2, zs)
    (g2,) = torch.autograd.grad(q2.sum(), (a2,))
    return float(F.cosine_similarity(g1.reshape(-1), g2.reshape(-1), dim=0).item())


# ---------------------------------------------------------------------------
# Gate 1: Calibration & OOD Separation (Real 2M MC Rollouts)
# ---------------------------------------------------------------------------


def run_gate1_calibration_ood(
    ck2: dict, ds2_train: dict, ds2_eval: dict, device: torch.device, args: Args
) -> tuple[KTDPreRMSNormCritic, KTDReadoutCriticOptimizer, dict]:
    print("\n=== GATE 1: Calibration & OOD Separation (2M MC Rollouts) ===", flush=True)
    cfg = copy.deepcopy(args)
    cfg.beta_td = 0.0  # pure policy evaluation against MC Y_true
    torch.manual_seed(1)
    critic = KTDPreRMSNormCritic(
        17, 6, zs_dim=256, hdim=256, m_dim=256, final_rms_norm=cfg.final_rms_norm, zero_init_head=True
    ).to(device)
    critic_targ = copy.deepcopy(critic)
    ktd = KTDReadoutCriticOptimizer(critic, cfg, device)
    gen = torch.Generator(device=device).manual_seed(42)

    for st in range(1, 601):
        x, a, zsa, zs, r, nd, xn, an, zsan, zsn, _ = _sample_batch(ds2_train, 256, gen)
        ktd.step(x, a, zsa, zs, r, nd, xn, an, zsan, zsn, critic_target=critic_targ, gamma=0.99)

    with torch.no_grad():
        q_ev, sig_ev = ktd.predict_q_and_std(ds2_eval["x"], ds2_eval["a"], ds2_eval["zsa"], ds2_eval["zs"])
        q_bar = q_ev.mean(dim=1)
        sig_bar = sig_ev.mean(dim=1)
        err_abs = (q_bar - ds2_eval["y_true"]).abs()
        spearman = _spearman(sig_bar, err_abs)
        norm_mse = float(((q_bar - ds2_eval["y_true"]) / sig_bar.clamp_min(1e-6)).square().mean().item())
        r2_val = _r2(q_bar, ds2_eval["y_true"])

        x_id = ds2_train["x"][:512]
        a_id = ck2["layout"].forward_single(x_id, ck2["mu"], "proj_box")
        zs_id = ck2["encoder"].zs(x_id)
        zsa_id = ck2["encoder"].zsa(zs_id, a_id)
        _, s_id = ktd.predict_q_and_std(x_id, a_id, zsa_id, zs_id)

        a_opp = -a_id
        _, s_opp = ktd.predict_q_and_std(x_id, a_opp, ck2["encoder"].zsa(zs_id, a_opp), zs_id)

        a_rnd = torch.empty_like(a_id).uniform_(-1.0, 1.0)
        _, s_rnd = ktd.predict_q_and_std(x_id, a_rnd, ck2["encoder"].zsa(zs_id, a_rnd), zs_id)

        x_xood = 5.0 * torch.randn_like(x_id)
        zs_xood = ck2["encoder"].zs(x_xood)
        _, s_xood = ktd.predict_q_and_std(x_xood, a_rnd, ck2["encoder"].zsa(zs_xood, a_rnd), zs_xood)

        id_med = float(s_id.mean(dim=1).median().item())
        opp_ratio = float(s_opp.mean(dim=1).median().item()) / max(id_med, 1e-8)
        rnd_ratio = float(s_rnd.mean(dim=1).median().item()) / max(id_med, 1e-8)
        xood_ratio = float(s_xood.mean(dim=1).median().item()) / max(id_med, 1e-8)

        q_id_ev, s_id_ev = ktd.predict_q_and_std(
            ds2_train["x"][:1024], ds2_train["a"][:1024], ds2_train["zsa"][:1024], ds2_train["zs"][:1024]
        )
        id_err = (q_id_ev.mean(dim=1) - ds2_train["y_true"][:1024]).abs()
        id_nmse = float((id_err / s_id_ev.mean(dim=1).clamp_min(1e-6)).square().mean().item())
        id_r2 = _r2(q_id_ev.mean(dim=1), ds2_train["y_true"][:1024])

    diag = ktd.diagnostics()
    res = {
        "spearman": spearman, "norm_mse": norm_mse, "id_nmse": id_nmse, "r2": r2_val, "id_r2": id_r2,
        "id_sigma": id_med, "opp_id": opp_ratio, "rnd_id": rnd_ratio, "xood_id": xood_ratio,
        "nu_ema": float(diag["ktd/nu_ema"].item()), "R_sqrt": float(diag["ktd/R_sqrt"].item()),
        "cond_vis": float(diag["ktd/cond_vis"].item()), "cond_td": float(diag["ktd/cond_td"].item()),
        "err_abs_med": float(err_abs.median().item()), "sig_eval_med": float(sig_bar.median().item()),
    }
    print(
        f"  R2={r2_val:.4f} (id_R2={id_r2:.4f}) | Spearman={spearman:.3f} (>=0.45) | "
        f"norm_mse={norm_mse:.3f} ([0.5,2.0]) (id_nmse={id_nmse:.3f}) | "
        f"id_sig={id_med:.2f} eval_sig_med={res['sig_eval_med']:.2f} eval_err_med={res['err_abs_med']:.2f} R_s={res['R_sqrt']:.2f}\n"
        f"  opp/id={opp_ratio:.2f} (>=3.0) | rnd/id={rnd_ratio:.2f} (>=2.5) | xood/id={xood_ratio:.2f} (>=10.0) | "
        f"nu_ema={res['nu_ema']:.3f} | cond=(vis={res['cond_vis']:.1f}, td={res['cond_td']:.1f})",
        flush=True,
    )
    ok = (
        spearman >= 0.45
        and opp_ratio >= 3.0
        and rnd_ratio >= 2.5
        and xood_ratio >= 10.0
        and 0.5 <= norm_mse <= 2.0
    )
    res["passed"] = ok
    print(f"  [GATE 1 {'PASS' if ok else 'FAIL'}]", flush=True)
    return critic, ktd, res


# ---------------------------------------------------------------------------
# Gate 2: Conditioning & Exact Q -> c*Q Scale Invariance (2,000 updates + Rank-1)
# ---------------------------------------------------------------------------


def run_gate2_conditioning_invariance(ds2_train: dict, device: torch.device, args: Args) -> dict:
    print("\n=== GATE 2: Conditioning & Scale Invariance (2,000 updates + Rank-1) ===", flush=True)
    scales = (1.0, 100.0, 1e4)
    q_finals = {}
    sig_finals = {}
    max_cond_all = 0.0
    max_chol_err = 0.0

    x_p, a_p, zsa_p, zs_p = ds2_train["x"][:128], ds2_train["a"][:128], ds2_train["zsa"][:128], ds2_train["zs"][:128]
    gen_idx = torch.Generator(device=device).manual_seed(777)
    all_idx = torch.randint(0, ds2_train["x"].shape[0], (2000, 256), device=device, generator=gen_idx)

    for c in scales:
        torch.manual_seed(11)
        critic = KTDPreRMSNormCritic(
            17, 6, zs_dim=256, hdim=256, m_dim=256, final_rms_norm=args.final_rms_norm, zero_init_head=True
        ).to(device)
        critic_targ = copy.deepcopy(critic)
        ktd = KTDReadoutCriticOptimizer(critic, args, device)

        for step in range(2000):
            idx = all_idx[step] if step < 1600 else all_idx[step, :1].expand(256)
            x, a, zsa, zs = ds2_train["x"][idx], ds2_train["a"][idx], ds2_train["zsa"][idx], ds2_train["zs"][idx]
            r = ds2_train["r"][idx] * c
            nd = ds2_train["nd"][idx]
            xn, an, zsan, zsn = ds2_train["x_next"][idx], ds2_train["a_next"][idx], ds2_train["zsa_next"][idx], ds2_train["zs_next"][idx]
            ktd.step(x, a, zsa, zs, r, nd, xn, an, zsan, zsn, critic_target=critic_targ, gamma=0.99)
            if (step + 1) % 200 == 0:
                d = ktd.diagnostics()
                cond_v = float(d["ktd/cond_max"].item())
                chol_e = float(d["ktd/chol_err"].item())
                assert math.isfinite(cond_v) and math.isfinite(chol_e), f"NaN at c={c} step={step}"
                max_cond_all = max(max_cond_all, cond_v)
                max_chol_err = max(max_chol_err, chol_e)

        q_p, s_p = ktd.predict_q_and_std(x_p, a_p, zsa_p, zs_p)
        assert torch.isfinite(q_p).all() and torch.isfinite(s_p).all()
        q_finals[c] = q_p / c
        sig_finals[c] = s_p / c

    q_inv_err = max(
        float((q_finals[c] - q_finals[1.0]).abs().max().item()) / float(q_finals[1.0].abs().mean().clamp_min(1e-6).item())
        for c in (100.0, 1e4)
    )
    sig_inv_err = max(
        float((sig_finals[c] - sig_finals[1.0]).abs().max().item()) / float(sig_finals[1.0].abs().mean().clamp_min(1e-6).item())
        for c in (100.0, 1e4)
    )
    inv_err = max(q_inv_err, sig_inv_err)
    ok = (max_cond_all <= 1e4) and (max_chol_err <= 1e-5) and (inv_err < 1e-3)
    print(
        f"  max_cond={max_cond_all:.2f} (<=1e4) | max_chol_err={max_chol_err:.2e} (<=1e-5) | "
        f"c_inv_err={inv_err:.2e} (q={q_inv_err:.2e}, sig={sig_inv_err:.2e}, <1e-3)",
        flush=True,
    )
    print(f"  [GATE 2 {'PASS' if ok else 'FAIL'}]", flush=True)
    return {"passed": ok, "max_cond": max_cond_all, "max_chol_err": max_chol_err, "inv_err": inv_err}


# ---------------------------------------------------------------------------
# Gate 3: Bellman Propagation & No Feature Collapse (512 steps vs Adam TD(0))
# ---------------------------------------------------------------------------


def run_gate3_bellman_propagation(
    ck2: dict, ds2_train: dict, ds2_eval: dict, device: torch.device, base_args: Args
) -> dict:
    print("\n=== GATE 3: Bellman Propagation & No Feature Collapse (512 steps) ===", flush=True)
    x_ev, a_ev, zsa_ev, zs_ev, y_ev = ds2_eval["x"], ds2_eval["a"], ds2_eval["zsa"], ds2_eval["zs"], ds2_eval["y_true"]
    y_mean = float(y_ev.mean().item())
    gen_idx = torch.Generator(device=device).manual_seed(303)
    steps_idx = torch.randint(0, ds2_train["x"].shape[0], (512, 256), device=device, generator=gen_idx)

    # Adam TD(0) baseline (lr=3e-4, hard_update=256) up to 2,560 steps
    torch.manual_seed(1)
    adam_c = KTDPreRMSNormCritic(
        17, 6, zs_dim=256, hdim=256, m_dim=256, final_rms_norm=base_args.final_rms_norm, zero_init_head=False
    ).to(device)
    adam_t = copy.deepcopy(adam_c)
    opt = torch.optim.Adam(adam_c.parameters(), lr=3e-4)
    adam_hit_step = 2561
    adam_r2_512 = 0.0
    adam_lag_512 = 1.0
    gen_extra = torch.Generator(device=device).manual_seed(304)
    for st in range(1, 2561):
        idx = steps_idx[st - 1] if st <= 512 else torch.randint(0, ds2_train["x"].shape[0], (256,), device=device, generator=gen_extra)
        x, a, zsa, zs = ds2_train["x"][idx], ds2_train["a"][idx], ds2_train["zsa"][idx], ds2_train["zs"][idx]
        r, nd = ds2_train["r"][idx], ds2_train["nd"][idx]
        xn, an, zsan, zsn = ds2_train["x_next"][idx], ds2_train["a_next"][idx], ds2_train["zsa_next"][idx], ds2_train["zs_next"][idx]
        with torch.no_grad():
            qn = adam_t(xn, an, zsan, zsn).min(dim=1).values
            yt = r + 0.99 * nd * qn
        q = adam_c(x, a, zsa, zs)
        loss = F.mse_loss(q, yt.unsqueeze(1).expand_as(q))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if st % 256 == 0:
            adam_t.load_state_dict(adam_c.state_dict())
        if st % 16 == 0:
            with torch.no_grad():
                qp = adam_c(x_ev, a_ev, zsa_ev, zs_ev).mean(dim=1)
                r2_v = _r2(qp, y_ev)
                lag_v = abs(float(qp.mean().item()) - y_mean) / max(abs(y_mean), 1e-6)
            if st == 512:
                adam_r2_512, adam_lag_512 = r2_v, lag_v
            if adam_hit_step > 2560 and r2_v > 0.85 and lag_v < 0.15:
                adam_hit_step = st
    print(f"  Adam TD(0) baseline: hit(R2>0.85 & lag<15%)={adam_hit_step} | @512: R2={adam_r2_512:.3f}, lag={adam_lag_512*100:.1f}%", flush=True)

    # Compare Bellman modes (self_cons vs twin_min) x tau_targ (1.0 vs 0.05)
    results = []
    default_row = None
    for bmode in ("self_cons", "twin_min"):
        for tau_targ in (1.0, 0.05):
            cfg = copy.deepcopy(base_args)
            cfg.ktd_bellman_mode = bmode
            cfg.tau_targ = tau_targ
            cfg.beta_td = 0.0
            torch.manual_seed(1)
            critic = KTDPreRMSNormCritic(
                17, 6, zs_dim=256, hdim=256, m_dim=256, final_rms_norm=cfg.final_rms_norm, zero_init_head=True
            ).to(device)
            critic_targ = copy.deepcopy(critic)
            ktd = KTDReadoutCriticOptimizer(critic, cfg, device)
            hit_step = 513
            for st in range(1, 513):
                idx = steps_idx[st - 1]
                x, a, zsa, zs = ds2_train["x"][idx], ds2_train["a"][idx], ds2_train["zsa"][idx], ds2_train["zs"][idx]
                r, nd = ds2_train["r"][idx], ds2_train["nd"][idx]
                xn, an, zsan, zsn = ds2_train["x_next"][idx], ds2_train["a_next"][idx], ds2_train["zsa_next"][idx], ds2_train["zs_next"][idx]
                ktd.step(x, a, zsa, zs, r, nd, xn, an, zsan, zsn, critic_target=critic_targ, gamma=0.99)
                if hit_step > 512 and (st <= 32 or st % 8 == 0):
                    with torch.no_grad():
                        qp = critic(x_ev, a_ev, zsa_ev, zs_ev).mean(dim=1)
                        r2_v = _r2(qp, y_ev)
                        lag_v = abs(float(qp.mean().item()) - y_mean) / max(abs(y_mean), 1e-6)
                    if r2_v > 0.85 and lag_v < 0.15:
                        hit_step = st

            with torch.no_grad():
                phi_ev = critic.forward_features(x_ev[:512], a_ev[:512], zsa_ev[:512], zs_ev[:512])
                q_all = critic(x_ev, a_ev, zsa_ev, zs_ev).mean(dim=1)
                r2_end = _r2(q_all, y_ev)
                lag_end = abs(float(q_all.mean().item()) - y_mean) / max(abs(y_mean), 1e-6)
                h_rank = 0.5 * (_eff_rank(phi_ev[0]) + _eff_rank(phi_ev[1]))
                health = inspect_ktd_critic_health(critic, x_ev[:512], a_ev[:512], zsa_ev[:512], zs_ev[:512])
                dead_q1 = float(health["critic/dead_q1_frac"].item())
                dead_q2 = float(health["critic/dead_q2_frac"].item())
                pr_rank = float(health["critic/h2_eff_rank"].item())
            g_cos = _grad_a_cos(critic, ck2["ref_critic"], ck2["encoder"], x_ev[:256], a_ev[:256], zs_ev[:256])
            speedup = float(adam_hit_step) / float(max(hit_step, 1))
            row = dict(
                mode=bmode, tau=tau_targ, hit=hit_step, speedup=speedup,
                r2=r2_end, lag=lag_end, h_rank=h_rank, pr_rank=pr_rank,
                grad_a_cos=g_cos, dead_q1=dead_q1, dead_q2=dead_q2,
            )
            results.append(row)
            if bmode == base_args.ktd_bellman_mode and abs(tau_targ - base_args.tau_targ) < 1e-6:
                default_row = row
            print(
                f"  mode={bmode:9s} tau={tau_targ:.2f} -> hit={hit_step:3d} ({speedup:6.1f}x vs Adam) | "
                f"R2={r2_end:.4f} (>=0.90) lag={lag_end*100:4.1f}% | h_rank={h_rank:5.1f} (pr={pr_rank:5.1f}, >=10) | "
                f"dead=({dead_q1:.4f},{dead_q2:.4f}) | grad_a_cos={g_cos:.3f} (>=0.75)",
                flush=True,
            )

    check = default_row if default_row is not None else results[0]
    ok = (
        (check["hit"] <= 512)
        and (check["speedup"] >= 5.0)
        and (check["r2"] >= 0.90)
        and (check["h_rank"] >= 10.0)
        and (check["grad_a_cos"] >= 0.75)
        and (check["dead_q1"] == 0.0)
        and (check["dead_q2"] == 0.0)
    )
    print(f"  [GATE 3 {'PASS' if ok else 'FAIL'}] default={check}", flush=True)
    return {"passed": ok, "default": check, "all": results, "adam_hit": adam_hit_step}


# ---------------------------------------------------------------------------
# Gate 4: NIS Gait-Shift Plasticity (1,000 steps 2M -> 6M)
# ---------------------------------------------------------------------------


def run_gate4_nis_gait_shift(
    ds2_train: dict, ds6_train: dict, ds6_eval: dict, device: torch.device, base_args: Args
) -> dict:
    print("\n=== GATE 4: NIS Gait-Shift Plasticity (1,000 steps 2M -> 6M) ===", flush=True)
    x6_ev, a6_ev, zsa6_ev, zs6_ev, y6_ev = ds6_eval["x"], ds6_eval["a"], ds6_eval["zsa"], ds6_eval["zs"], ds6_eval["y_true"]

    def _run_shift(kappa_nis: float):
        cfg = copy.deepcopy(base_args)
        cfg.ktd_kappa_nis = kappa_nis
        cfg.beta_td = 0.0
        torch.manual_seed(2)
        critic = KTDPreRMSNormCritic(
            17, 6, zs_dim=256, hdim=256, m_dim=256, final_rms_norm=cfg.final_rms_norm, zero_init_head=True
        ).to(device)
        critic_targ = copy.deepcopy(critic)
        ktd = KTDReadoutCriticOptimizer(critic, cfg, device)
        gen = torch.Generator(device=device).manual_seed(404)

        for _ in range(1000):
            x, a, zsa, zs, r, nd, xn, an, zsan, zsn, _ = _sample_batch(ds2_train, 256, gen)
            ktd.step(x, a, zsa, zs, r, nd, xn, an, zsan, zsn, critic_target=critic_targ, gamma=0.99)

        with torch.no_grad():
            _, sig_pre_2m = ktd.predict_q_and_std(ds2_train["x"][:512], ds2_train["a"][:512], ds2_train["zsa"][:512], ds2_train["zs"][:512])
            sig_pre = float(sig_pre_2m.mean().item())
            nu_pre = float(ktd.nu_ema.mean().item())

        max_nu_16 = 0.0
        max_sig_ratio = 0.0
        adapt_step = 513
        for st in range(1, 513):
            x, a, zsa, zs, r, nd, xn, an, zsan, zsn, _ = _sample_batch(ds6_train, 256, gen)
            ktd.step(x, a, zsa, zs, r, nd, xn, an, zsan, zsn, critic_target=critic_targ, gamma=0.99)
            if st <= 16:
                max_nu_16 = max(max_nu_16, float(ktd.nu_ema.mean().item()))
            if st <= 64 and st % 4 == 0:
                with torch.no_grad():
                    _, sig_now = ktd.predict_q_and_std(x6_ev[:512], a6_ev[:512], zsa6_ev[:512], zs6_ev[:512])
                    max_sig_ratio = max(max_sig_ratio, float(sig_now.mean().item()) / max(sig_pre, 1e-8))
            if adapt_step > 512 and st % 4 == 0:
                with torch.no_grad():
                    qp = critic(x6_ev, a6_ev, zsa6_ev, zs6_ev).mean(dim=1)
                    if _r2(qp, y6_ev) > 0.85:
                        adapt_step = st
        with torch.no_grad():
            r2_final = _r2(critic(x6_ev, a6_ev, zsa6_ev, zs6_ev).mean(dim=1), y6_ev)
        return dict(nu_pre=nu_pre, max_nu_16=max_nu_16, sig_pre=sig_pre, max_sig_ratio=max_sig_ratio, adapt_step=adapt_step, r2_final=r2_final)

    res_on = _run_shift(base_args.ktd_kappa_nis)
    res_off = _run_shift(0.0)
    speedup = float(res_off["adapt_step"]) / float(max(res_on["adapt_step"], 1))
    print(
        f"  kappa_nis={base_args.ktd_kappa_nis}: nu_pre={res_on['nu_pre']:.2f} max_nu@16={res_on['max_nu_16']:.2f} (>2.0) | "
        f"sig_inflate={res_on['max_sig_ratio']:.2f}x (>=1.5x) | adapt_step={res_on['adapt_step']} (r2_end={res_on['r2_final']:.3f})\n"
        f"  kappa_nis=0.0:  adapt_step={res_off['adapt_step']} (r2_end={res_off['r2_final']:.3f}) | speedup={speedup:.2f}x (>=3.0x)",
        flush=True,
    )
    ok = (res_on["max_nu_16"] > 2.0) and (res_on["max_sig_ratio"] >= 1.5) and (speedup >= 3.0) and (res_on["r2_final"] >= 0.85)
    print(f"  [GATE 4 {'PASS' if ok else 'FAIL'}]", flush=True)
    return {"passed": ok, "on": res_on, "off": res_off, "speedup": speedup}


# ---------------------------------------------------------------------------
# Gate 5: Calibrated IFT Thompson Sampling + Live HalfCheetah + Throughput
# ---------------------------------------------------------------------------


def run_gate5_ift_thompson_and_speed(
    ck2: dict, ds2_train: dict, critic: KTDPreRMSNormCritic, ktd: KTDReadoutCriticOptimizer,
    device: torch.device, args: Args,
) -> dict:
    print("\n=== GATE 5: Calibrated IFT Thompson + Live Episodes + Throughput ===", flush=True)
    layout = ck2["layout"]
    mu = torch.nn.Parameter(ck2["mu"].clone())
    bng = FastActorHAABNGOptimizer(layout, mu, args, device)
    x_curv = ds2_train["x"][:256]
    zs_curv = ck2["encoder"].zs(x_curv)

    for k in range(32):
        off = (k * 256) % (ds2_train["x"].shape[0] - 256)
        xb = ds2_train["x"][off : off + 256]
        zsb = ds2_train["zs"][off : off + 256]
        bng.update_curvature(xb, zsb, critic, ck2["encoder"], init_tau_if_zero=(k == 0), compute_align=(k == 31))

    a_probe = layout.forward_single(x_curv, mu, "proj_box").detach().requires_grad_(True)
    q_bar = eval_q_bar_detached(critic, ck2["encoder"], x_curv, a_probe, zs_curv)
    (grad_a_q,) = torch.autograd.grad(q_bar.sum(), (a_probe,))
    grad_q_rms = float(grad_a_q.square().mean().sqrt().item())

    da_raw_list, cap_list, ratio_list, cos_list, dws = [], [], [], [], []
    gen_ts = torch.Generator(device=device).manual_seed(505)
    for _ in range(3):
        compute_ift_thompson_delta(
            layout, mu, bng, critic, ktd, ck2["encoder"], x_curv, zs_curv,
            ift_denom=args.epi_ift_denom, q_tr=args.epi_q_tr, da_cap=args.epi_da_cap,
        )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(64):
        dw, st = compute_ift_thompson_delta(
            layout, mu, bng, critic, ktd, ck2["encoder"], x_curv, zs_curv,
            ift_denom=args.epi_ift_denom, q_tr=args.epi_q_tr, da_cap=args.epi_da_cap,
            generator=gen_ts,
        )
        da_raw_list.append(st["da_rms_raw"])
        cap_list.append(st["cap_hit"])
        ratio_list.append(st["grad_u_rms"] / max(grad_q_rms, 1e-8))
        cos_list.append(st["thompson_cos"])
        dws.append(dw.detach())
    torch.cuda.synchronize()
    reset_ms = (time.perf_counter() - t0) * 1000.0 / 64.0

    # Live 10 HalfCheetah episodes: env0 = clean mu, envs 1..9 = sampled W_ep
    envs = make_mujoco_vector_env("HalfCheetah-v4", 10, num_threads=2)
    w_all = torch.stack([mu.detach()] + [mu.detach() + dws[i] for i in range(9)], dim=0)
    obs, _ = envs.reset(seed=909)
    mean_np, inv_std_np = ck2["obs_mean"], ck2["obs_inv_std"]
    ep_rets = np.zeros(10, dtype=np.float64)
    done_mask = np.zeros(10, dtype=bool)
    with torch.no_grad():
        for _ in range(1000):
            x_n = torch.from_numpy((obs.astype(np.float32) - mean_np) * inv_std_np).to(device)
            acts = torch.stack([layout.forward_single(x_n[e : e + 1], w_all[e], "proj_box")[0] for e in range(10)], dim=0)
            obs, r, term, trunc, _ = envs.step(acts.cpu().numpy())
            ep_rets += np.where(done_mask, 0.0, r)
            done_mask |= np.logical_or(term, trunc)
            if done_mask.all():
                break
    envs.close()
    env0_ret = float(ep_rets[0])
    exp_ret = float(ep_rets[1:].mean())
    ret_ratio = exp_ret / max(abs(env0_ret), 1e-6)

    # Split-graphed amortized critic step throughput over 256 steps (mirrors production agent!)
    critic_b = copy.deepcopy(critic)
    ktd_b = KTDReadoutCriticOptimizer(critic_b, args, device)
    ktd_b.M_vis.copy_(ktd.M_vis)
    ktd_b.L_vis.copy_(ktd.L_vis)
    ktd_b.A_td.copy_(ktd.A_td)
    ktd_b.n_td.copy_(ktd.n_td)
    ktd_b.w.copy_(ktd.w)
    ktd_b.R_t.copy_(ktd.R_t)
    ktd_b.step_count = ktd.step_count

    gen_b = torch.Generator(device=device).manual_seed(606)
    b0 = _sample_batch(ds2_train, 256, gen_b)
    sx, sa, szsa, szs, sr, snd, sxn, san, szsan, szsn = [t.clone() for t in b0[:10]]
    phi_c_buf = torch.zeros(2, 256, 256, device=device, dtype=torch.float32)
    phi_n_buf = torch.zeros(2, 256, 256, device=device, dtype=torch.float32)
    w_phi_buf = torch.zeros(2, 256, device=device, dtype=torch.float32)
    b_n_buf = torch.zeros(2, device=device, dtype=torch.float32)
    y_n_buf = torch.zeros(2, 256, device=device, dtype=torch.float32)
    W_b_buf = torch.ones(2, 256, device=device, dtype=torch.float32)
    lr_s_buf = torch.ones((), device=device, dtype=torch.float32)

    torch._dynamo.config.trace_autograd_ops = True
    feat_c = torch.compile(lambda: (
        critic_b.forward_features(sx, sa, szsa, szs, amp=args.critic_amp_fp16, detached=True),
        critic_b.forward_features(sxn, san, szsan, szsn, amp=args.critic_amp_fp16, detached=True),
    ))
    trunk_c = torch.compile(lambda: ktd_b.trunk_step_fn(
        sx, sa, szsa, szs, w_phi_buf, b_n_buf, y_n_buf, W_b_buf, lr_s_buf, amp=args.critic_amp_fp16
    ))

    def _cap_feat():
        with torch.no_grad():
            pc, pn = feat_c()
            phi_c_buf.copy_(pc)
            phi_n_buf.copy_(pn)

    def _cap_trunk():
        trunk_c()

    torch.cuda.synchronize()
    s_cap = torch.cuda.Stream(device=device)
    s_cap.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s_cap):
        for _ in range(4):
            _cap_feat()
            _cap_trunk()
    s_cap.synchronize()
    g_feat, g_trunk = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_feat, stream=s_cap):
        _cap_feat()
    with torch.cuda.graph(g_trunk, stream=s_cap):
        _cap_trunk()
    s_cap.synchronize()
    torch.cuda.current_stream(device).wait_stream(s_cap)

    def _graphed_step():
        g_feat.replay()
        wp, bn, yn, wb, lrs, _, _ = ktd_b.readout_step_from_features(phi_c_buf, phi_n_buf, sr, snd, gamma=0.99)
        w_phi_buf.copy_(wp); b_n_buf.copy_(bn); y_n_buf.copy_(yn); W_b_buf.copy_(wb); lr_s_buf.copy_(lrs)
        g_trunk.replay()

    for _ in range(8):
        _graphed_step()
    torch.cuda.synchronize()
    t_c0 = time.perf_counter()
    for _ in range(256):
        _graphed_step()
    torch.cuda.synchronize()
    critic_ms = (time.perf_counter() - t_c0) * 1000.0 / 256.0

    torch.cuda.synchronize()
    t_e0 = time.perf_counter()
    for _ in range(64):
        ktd_b.step(sx, sa, szsa, szs, sr, snd, sxn, san, szsan, szsn, gamma=0.99)
    torch.cuda.synchronize()
    critic_eager_ms = (time.perf_counter() - t_e0) * 1000.0 / 64.0

    da_raw_med = float(np.median(da_raw_list))
    cap_hit_pct = 100.0 * float(np.mean(cap_list))
    grad_ratio_med = float(np.median(ratio_list))
    cos_med = float(np.median(cos_list))

    print(
        f"  da_rms_raw={da_raw_med:.4f} ([0.05,0.18]) | cap_hit={cap_hit_pct:.1f}% (<5%) | "
        f"||grad_a u_ep||/||grad_a Q||={grad_ratio_med:.3f} ([0.05,0.35]) | cos={cos_med:.3f}\n"
        f"  env0_ret={env0_ret:.1f} | explorer_ret={exp_ret:.1f} (ratio={ret_ratio:.3f}, >=0.85)\n"
        f"  critic_step: graphed={critic_ms:.3f} ms (<=0.35ms) | eager={critic_eager_ms:.3f} ms | "
        f"reset={reset_ms:.3f} ms (<=1.5ms)",
        flush=True,
    )
    ok = (
        0.05 <= da_raw_med <= 0.18
        and cap_hit_pct < 5.0
        and 0.05 <= grad_ratio_med <= 0.35
        and ret_ratio >= 0.85
        and critic_ms <= 0.35
        and reset_ms <= 1.5
    )
    print(f"  [GATE 5 {'PASS' if ok else 'FAIL'}]", flush=True)
    return {
        "passed": ok, "da_rms_raw": da_raw_med, "cap_hit_pct": cap_hit_pct,
        "grad_ratio": grad_ratio_med, "cos": cos_med, "env0_ret": env0_ret,
        "exp_ret": exp_ret, "ret_ratio": ret_ratio, "critic_ms": critic_ms,
        "critic_eager_ms": critic_eager_ms, "reset_ms": reset_ms,
    }


# ---------------------------------------------------------------------------
# E2E Check: 40,960-step HalfCheetah-v4 CUDA-Graphed Trainer
# ---------------------------------------------------------------------------


def run_e2e_cuda_graph_check() -> dict:
    print("\n=== E2E CHECK: 40,960-step HalfCheetah-v4 CUDA-Graphed Trainer ===", flush=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ktd_readout_e2e_"))
    try:
        cfg = Args(
            env_id="HalfCheetah-v4",
            exp_name="ktd_readout_v1_e2e",
            seed=1,
            num_envs=16,
            env_threads=2,
            total_timesteps=40_960,
            eval_freq=20_480,
            eval_eps=4,
            save_model=False,
            compile=True,
            use_cuda_graphs=True,
            explore_mode="actor_bng",
            traj_max_backup=True,
            nonlocal_pull=False,
            run_dir=str(tmp_dir),
        )
        summary = train(cfg)
        sps = float(summary["sps"])
        ll = summary["last_logged"]
        ev_ret = summary["eval_returns"][-1][1] if summary["eval_returns"] else float("nan")
        dead1 = float(ll.get("critic/dead_q1_frac", 1.0))
        dead2 = float(ll.get("critic/dead_q2_frac", 1.0))
        h_rank = float(ll.get("critic/h2_eff_rank", 0.0))
        cond_max = float(ll.get("ktd/cond_max", 1e9))
        chol_ok = float(ll.get("ktd/chol_ok", 0.0))

        # Also verify ktd_ift_ts episode-reset path works cleanly on the live agent!
        dw_ts, st_ts = summary["agent"].sample_ift_thompson_delta()
        ts_ok = bool(torch.isfinite(dw_ts).all().item())

        ok = (
            math.isfinite(ev_ret)
            and sps >= 3000.0
            and dead1 == 0.0
            and dead2 == 0.0
            and h_rank >= 10.0
            and cond_max <= 1e4
            and chol_ok == 1.0
            and ts_ok
        )
        print(
            f"  steps={summary['global_step']} updates={summary['training_steps']} | SPS={sps:.0f} | "
            f"eval_ret={ev_ret:.1f} | h2_rank={h_rank:.1f} | dead=({dead1:.4f},{dead2:.4f}) | "
            f"cond_max={cond_max:.1f} | chol_ok={chol_ok:.0f} | upd_ms={summary['update_ms_per_rollout']:.2f} | "
            f"ift_ts_ok={ts_ok} (da_raw={st_ts['da_rms_raw']:.4f})",
            flush=True,
        )
        print(f"  [E2E CHECK {'PASS' if ok else 'FAIL'}]", flush=True)
        return {"passed": ok, "sps": sps, "eval_ret": ev_ret, "h_rank": h_rank, "cond_max": cond_max}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(device)}", flush=True)

    print("\nLoading 2M & 6M checkpoints and collecting fresh HalfCheetah-v4 MC rollouts...", flush=True)
    ck2 = _load_ckpt(CKPT_2M, device)
    ck6 = _load_ckpt(CKPT_6M, device)
    ds2_train = collect_mc_dataset(ck2, device, num_envs=16, horizon=800, keep_steps=400, noise_std=0.02, seed=101)
    ds2_eval = collect_mc_dataset(ck2, device, num_envs=16, horizon=800, keep_steps=160, noise_std=0.0, seed=202)
    ds2_cal_imp = collect_impulse_mc_dataset(ck2, device, num_chunks=12, num_envs=16, max_noise=0.50, seed=250)
    ds2_cal = {
        k: torch.cat([ds2_cal_imp[k], ds2_eval[k][:256]], dim=0)
        for k in ("x", "a", "y_true", "zs", "zsa")
    }
    ds6_train = collect_mc_dataset(ck6, device, num_envs=16, horizon=800, keep_steps=400, noise_std=0.02, seed=303)
    ds6_eval = collect_mc_dataset(ck6, device, num_envs=16, horizon=800, keep_steps=160, noise_std=0.0, seed=404)
    print(
        f"  2M: train N={ds2_train['x'].shape[0]}, Y_true_mean={ds2_train['y_true'].mean().item():.1f}, "
        f"ep_ret~{ds2_train['mean_ep_ret']:.1f}\n"
        f"  6M: train N={ds6_train['x'].shape[0]}, Y_true_mean={ds6_train['y_true'].mean().item():.1f}, "
        f"ep_ret~{ds6_train['mean_ep_ret']:.1f}",
        flush=True,
    )

    args = Args()
    critic_g1, ktd_g1, r1 = run_gate1_calibration_ood(ck2, ds2_train, ds2_cal, device, args)
    r2 = run_gate2_conditioning_invariance(ds2_train, device, args)
    r3 = run_gate3_bellman_propagation(ck2, ds2_train, ds2_eval, device, args)
    r4 = run_gate4_nis_gait_shift(ds2_train, ds6_train, ds6_eval, device, args)
    r5 = run_gate5_ift_thompson_and_speed(ck2, ds2_train, critic_g1, ktd_g1, device, args)
    r_e2e = run_e2e_cuda_graph_check()

    all_pass = all(r["passed"] for r in (r1, r2, r3, r4, r5, r_e2e))
    print("\n================ 5-GATE + E2E SUMMARY ================", flush=True)
    for i, r in enumerate((r1, r2, r3, r4, r5), start=1):
        print(f"  Gate {i}: {'PASS' if r['passed'] else 'FAIL'}", flush=True)
    print(f"  E2E:    {'PASS' if r_e2e['passed'] else 'FAIL'} (SPS={r_e2e['sps']:.0f})", flush=True)
    print(f"  OVERALL: {'ALL PASS' if all_pass else 'FAILED'}", flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
