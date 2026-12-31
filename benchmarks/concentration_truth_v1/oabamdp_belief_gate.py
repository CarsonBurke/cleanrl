"""60-second offline OABAMDP-OPD dynamics belief gate on HalfCheetah-v4.

Tests exact FP64 whole-life action-conditional dynamics+reward belief (W_hat, G_t^-1, Sigma_out)
over fixed asinh-scaled physical (s, a) -> (Delta s, r) on saved qsd_checkpoint_dense_v1 checkpoints
(0.5M, 1.5M, 3.0M, 5.0M -> 200k absorbed real steps) against all 4 Red-Team OABAMDP gates:
  1. Prequential calibration (Set A, next unseen rollout BEFORE absorption): median z^2 in [0.5, 2.0]
     and Spearman correlation with true squared miss.
  2. Action OOD separation (Set B uniform/perturbed actions vs Set A): leverage ratio >= 3x, AUROC >= 0.85.
  3. Regime OOD separation (Set C pitched/inverted/high-speed states vs Set A): ratio >= 5x after 200k steps.
  4. Decision-weighted OPD sigma_OPD(s, a) with real g_s' = gamma * grad_s' Q_pay: p99/p50 < 10,
     Lai-scaled beta * sigma_OPD / |r| in [0.05, 0.5] in-dist and [0.5, 3.0] OOD, plus grad_a smoothness.

Pre-registered guesses:
  - Fixed asinh + RFF_512 and RFF_1024 both pass Gate 2 (AUROC > 0.90) and Gate 3 (>5x after 200k steps).
  - Raw homoscedastic Sigma_out from absorbed rows is overconfident (>3x); 2-scalar prequential
    calibration (or prequential residual covariance) brings median z^2 into [0.7, 1.5].
  - Raw grad_s' Q_pay has heavy tails (p99/p50 > 10); norm-clipped g_s' brings p99/p50 < 5.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mujoco import rollout
from scipy.stats import spearmanr
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import (
    FastEnsAgent,
    eval_heads_from_terms,
    precompute_ensemble_state_terms,
)
from cleanrl.shared.runtime import configure_runtime

CKPT_DIR = Path("runs/HalfCheetah-v4__qsd_checkpoint_dense_v1__1__1797987179")
CKPTS = ["checkpoint_0.5M.pt", "checkpoint_1.5M.pt", "checkpoint_3M.pt", "checkpoint_5M.pt"]

# Fixed physical scales for HalfCheetah-v4 17D obs: [z, pitch, 6 joint angles, vx, vz, vpitch, 6 joint vels]
PHYS_SCALE = torch.tensor(
    [0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 2.0, 5.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
    dtype=torch.float64,
)


def auroc(pos, neg):
    x = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    n1, n0 = len(pos), len(neg)
    return (ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


class FixedRFFMap:
    """Stationary, drift-free feature map: [1, asinh(s/s0), a, a^2, multi-scale RFF(asinh(s/s0), a)]."""

    def __init__(self, rff_dim: int, lengthscales=(1.5,), seed: int = 7, device="cuda"):
        self.rff_dim = rff_dim
        self.phys_scale = PHYS_SCALE.to(device)
        gen = torch.Generator(device=device).manual_seed(seed)
        n_scales = len(lengthscales)
        parts_W, parts_b = [], []
        rem = rff_dim
        for idx, ls in enumerate(lengthscales):
            k = rem if idx == n_scales - 1 else rff_dim // n_scales
            rem -= k
            parts_W.append(torch.randn(23, k, generator=gen, device=device, dtype=torch.float64) / ls)
            parts_b.append(torch.rand(k, generator=gen, device=device, dtype=torch.float64) * (2.0 * np.pi))
        self.W = torch.cat(parts_W, dim=1)
        self.b = torch.cat(parts_b, dim=0)
        self.out_dim = 1 + 17 + 6 + 6 + rff_dim

    def __call__(self, s_raw: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        s_f = torch.asinh(s_raw.double() / self.phys_scale)
        a_f = a.double()
        x = torch.cat([s_f, a_f], dim=-1)
        rff = torch.cos(x @ self.W + self.b) * np.sqrt(2.0 / self.rff_dim)
        ones = torch.ones((*s_f.shape[:-1], 1), device=s_f.device, dtype=torch.float64)
        return torch.cat([ones, s_f, a_f, a_f * a_f, rff], dim=-1)


class ExactFP64DynamicsBelief:
    """Whole-life exact FP64 ridge/Bayesian linear regression for (s, a) -> (Delta s, r) with prequential calib."""

    def __init__(self, fmap: FixedRFFMap, ridge: float = 1.0, out_dim: int = 18, device="cuda"):
        self.fmap = fmap
        self.d = fmap.out_dim
        self.out_dim = out_dim
        self.ridge = ridge
        self.device = device
        self.G = ridge * torch.eye(self.d, device=device, dtype=torch.float64)
        self.XY = torch.zeros((self.d, out_dim), device=device, dtype=torch.float64)
        self.W = torch.zeros((self.d, out_dim), device=device, dtype=torch.float64)
        self.L = torch.linalg.cholesky(self.G)
        # Prequential per-output calibration: E[e_j^2] ~= floor_j + scale_j * lev(s,a)
        self.preq_var = torch.ones(out_dim, device=device, dtype=torch.float64)
        self.preq_floor = torch.full((out_dim,), 1e-3, device=device, dtype=torch.float64)
        self.preq_scale = torch.ones(out_dim, device=device, dtype=torch.float64)
        self.n_obs = 0

    def leverage(self, phi: torch.Tensor) -> torch.Tensor:
        """Exact phi^T G^-1 phi in FP64."""
        v = torch.linalg.solve_triangular(self.L, phi.T, upper=False)
        return v.square().sum(0)

    def predict(self, phi: torch.Tensor) -> torch.Tensor:
        return phi @ self.W

    def prequential_score_and_calibrate(self, s_raw, a, y):
        """Score BEFORE absorbing; fit 2-scalar prequential calibration (floor, scale) per output."""
        phi = self.fmap(s_raw, a)
        lev = self.leverage(phi)  # [N]
        pred = self.predict(phi)
        err2 = (y.double() - pred).square()  # [N, 18]
        # Standardized residual using CURRENT prequential calibration (honest before refit!)
        pred_var = self.preq_floor[None, :] + self.preq_scale[None, :] * lev[:, None]
        z2_per_row = (err2 / pred_var.clamp_min(1e-8)).mean(dim=-1)
        # Also raw homoscedastic z2 using absorbed sigma_out * (1 + lev)
        raw_z2 = (err2 / (self.preq_var[None, :] * (1.0 + lev[:, None]).clamp_min(1e-8))).mean(dim=-1)
        rho = spearmanr(lev.cpu().numpy(), err2.mean(-1).cpu().numpy()).statistic

        # Update prequential calibration via Gaussian marginal NLL on (log_floor, log_scale) -> err2
        # min sum_i [ log(f_m + c_m * h_i) + e_{i,m}^2 / (f_m + c_m * h_i) ]
        log_f = torch.log(self.preq_floor.clamp_min(1e-6)).detach().clone().requires_grad_(True)
        log_c = torch.log(self.preq_scale.clamp_min(1e-6)).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([log_f, log_c], lr=0.2)
        with torch.enable_grad():
            for _ in range(40):
                v = log_f.exp()[None, :] + log_c.exp()[None, :] * lev[:, None]
                nll = (torch.log(v) + err2 / v).mean()
                opt.zero_grad()
                nll.backward()
                opt.step()
        alpha = 1.0 if self.n_obs <= 60000 else 0.5
        self.preq_floor = (1.0 - alpha) * self.preq_floor + alpha * log_f.detach().exp().clamp(1e-6, 1e4)
        self.preq_scale = (1.0 - alpha) * self.preq_scale + alpha * log_c.detach().exp().clamp(1e-6, 1e6)
        self.preq_var = (1.0 - alpha) * self.preq_var + alpha * err2.mean(0).clamp_min(1e-6)
        epi_frac = float(((self.preq_scale[None, :] * lev[:, None]) / (self.preq_floor[None, :] + self.preq_scale[None, :] * lev[:, None])).mean())
        y_var = y.double().var(0).clamp_min(1e-8)
        r2_ds = float(1.0 - err2[:, :17].mean(0).sum() / y_var[:17].sum())
        r2_r = float(1.0 - err2[:, 17].mean() / y_var[17])
        return {
            "med_z2_preq": float(z2_per_row.median()),
            "mean_z2_preq": float(z2_per_row.mean()),
            "med_z2_raw": float(raw_z2.median()),
            "spearman_lev_err2": float(rho),
            "lev_med": float(lev.median()),
            "lev_p90": float(lev.quantile(0.90)),
            "epi_frac": epi_frac,
            "r2_ds": r2_ds,
            "r2_r": r2_r,
        }

    def absorb(self, s_raw, a, y, chunk=8192):
        N = len(s_raw)
        for i in range(0, N, chunk):
            phi = self.fmap(s_raw[i:i+chunk], a[i:i+chunk])
            yi = y[i:i+chunk].double()
            self.G += phi.T @ phi
            self.XY += phi.T @ yi
        self.L = torch.linalg.cholesky(self.G)
        self.W = torch.cholesky_solve(self.XY, self.L)
        self.n_obs += N


def collect_rollout(ck, agent, model, E=64, T=780):
    """Collect E*T (~50k) real MuJoCo transitions (s_raw, a, ds_raw, r) from checkpoint policy."""
    norm = lambda raw, who: ((raw - ck["obs_means"][who]) / ck["obs_scales"][who]).clamp(-10, 10)
    draw = lambda a, b: 2 * Beta(a, b).sample().clamp(1e-6, 1 - 1e-6) - 1
    raw_all, who_all = ck["raw_observations"].float(), ck["env_ids"].flatten().long()
    pick = torch.randperm(len(raw_all), device="cuda")[:E]
    who = who_all[pick]
    st = np.concatenate((np.zeros((E, 1)), raw_all[pick].double().cpu().numpy()), 1)
    warm = np.zeros((E, model.nv))
    THREADS = 4
    data = [mujoco.MjData(model) for _ in range(THREADS)]
    shards = np.array_split(np.arange(E), THREADS)
    dt = 5 * model.opt.timestep

    def go(i, ctrl):
        k = shards[i]
        out, _ = rollout.rollout(
            model, data[i], st[k], np.repeat(ctrl[k, None], 5, 1),
            initial_time=np.zeros((len(k), 1)), initial_warmstart=warm[k],
        )
        return k, out[:, -1]

    S_list, A_list, Y_list, WHO_list = [], [], [], []
    with ThreadPoolExecutor(THREADS) as pool:
        for _ in range(T):
            s_cur = torch.as_tensor(st[:, 1:], device="cuda", dtype=torch.float32)
            obs = norm(s_cur, who)
            a_p, b_p = agent.policy(obs)
            act = draw(a_p, b_p)
            ctrl = act.double().cpu().numpy()
            before = st[:, 0].copy()
            for k, out in pool.map(go, range(THREADS), [ctrl] * THREADS):
                st[k] = out
            s_nxt = torch.as_tensor(st[:, 1:], device="cuda", dtype=torch.float32)
            rew = torch.as_tensor((st[:, 0] - before) / dt - 0.1 * np.square(ctrl).sum(1), device="cuda", dtype=torch.float32)
            y = torch.cat([s_nxt - s_cur, rew[:, None]], dim=-1)
            S_list.append(s_cur)
            A_list.append(act)
            Y_list.append(y)
            WHO_list.append(who)
    return torch.cat(S_list), torch.cat(A_list), torch.cat(Y_list), torch.cat(WHO_list)


def compute_grad_s_V(ck, args, agent, s_raw, who, n_eval=1024):
    """Compute g_s' = gamma * d V_pay(s') / d s'_raw via autograd on Qbar(s', mu(s'))."""
    idx = torch.randperm(len(s_raw), device="cuda")[:n_eval]
    sr = s_raw[idx].detach().clone().requires_grad_(True)
    wh = who[idx]
    mean_o = ck["obs_means"][wh]
    scale_o = ck["obs_scales"][wh]
    enc, crit = agent.fixed_encoder, agent.critic
    heads, zs_dim = crit.q0_w.shape[0], enc.zs3.out_features
    with torch.enable_grad():
        obs = ((sr - mean_o) / scale_o).clamp(-10, 10)
        with torch.no_grad():
            a_p, b_p = agent.policy(obs)
            act_mu = (2.0 * a_p / (a_p + b_p) - 1.0).detach()
        zs = enc.zs(obs)
        zsa1_base = torch.nn.functional.linear(zs, enc.zsa1.weight[:, :zs_dim], enc.zsa1.bias)
        q0_s = torch.bmm(obs.unsqueeze(0).expand(heads, -1, -1), crit.q0_w[:, :17, :]) + crit.q0_b
        q1_zs = torch.bmm(zs.unsqueeze(0).expand(heads, -1, -1), crit.q1_w[:, 2 * zs_dim :, :]) + crit.q1_b
        qbar = eval_heads_from_terms(
            enc, crit, act_mu.unsqueeze(0), zsa1_base, q0_s, q1_zs,
            state_dim=17, zs_dim=zs_dim, dtype=torch.float32,
        )[0].mean(-1)
        g_s = torch.autograd.grad(qbar.sum(), sr)[0]
    return float(args.gamma) * g_s.detach().double(), sr.detach(), act_mu.detach(), float(qbar.detach().abs().mean())


def main():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    torch.manual_seed(1)
    np.random.seed(1)
    torch.cuda.set_per_process_memory_fraction(0.25)
    torch.set_grad_enabled(False)

    envs = None
    datasets = []
    agents = []
    for name in CKPTS:
        ck = torch.load(CKPT_DIR / name, map_location="cuda", weights_only=False)
        args = SimpleNamespace(**ck["args"])
        if envs is None:
            envs = make_training_env(args, "oabamdp_belief_gate")
        agent = FastEnsAgent(envs, args).cuda()
        agent.load_state_dict(ck["agent"])
        agent.eval()
        S, A, Y, W = collect_rollout(ck, agent, envs._bases[0].model, E=64, T=782)  # ~50k transitions each
        datasets.append((name, ck, args, S, A, Y, W))
        agents.append(agent)
    print(f"Collected {len(datasets)} rollouts x {len(datasets[0][3]):,} transitions = {sum(len(d[3]) for d in datasets):,} total")

    for rff_dim, lss in [(256, (1.5,)), (512, (1.5, 0.5)), (1024, (1.5, 0.5))]:
        print(f"\n================ RFF dim={rff_dim}, lengthscales={lss} ================")
        fmap = FixedRFFMap(rff_dim=rff_dim, lengthscales=lss, seed=7)
        belief = ExactFP64DynamicsBelief(fmap, ridge=1.0)

        for k, ((name, ck, args, S, A, Y, W), agent) in enumerate(zip(datasets, agents)):
            # Gate 1: prequential score BEFORE absorbing
            if k > 0:
                sc = belief.prequential_score_and_calibrate(S[:10000], A[:10000], Y[:10000])
                # Gate 2: Action OOD (Set B: uniform random actions & +/-0.5 perturbed actions)
                s_sub, a_sub = S[:4096], A[:4096]
                lev_in = belief.leverage(fmap(s_sub, a_sub)).cpu().numpy()
                a_unif = torch.empty_like(a_sub).uniform_(-1.0, 1.0)
                a_pert = (a_sub + 0.5 * torch.sign(torch.randn_like(a_sub))).clamp(-1.0, 1.0)
                lev_unif = belief.leverage(fmap(s_sub, a_unif)).cpu().numpy()
                lev_pert = belief.leverage(fmap(s_sub, a_pert)).cpu().numpy()
                # Gate 3: Regime OOD (Set C: pitched/inverted states pitch in [1.5, 3.1], vz/vpitch varied)
                s_roll = s_sub.clone()
                s_roll[:, 1] = torch.empty(len(s_roll), device="cuda").uniform_(1.5, 3.14)  # inverted/rolling pitch
                s_roll[:, 10] = torch.empty(len(s_roll), device="cuda").uniform_(4.0, 12.0)  # angular velocity
                lev_roll = belief.leverage(fmap(s_roll, a_sub)).cpu().numpy()

                # Gate 4: Decision-weighted sigma_OPD with real g_s' = gamma * grad_s' Q_pay
                g_s, sr_g, a_g, q_mag = compute_grad_s_V(ck, args, agent, S, W, n_eval=1024)
                g_norm = g_s.norm(dim=-1)
                g_s_clip = g_s * (g_norm.clamp_max(g_norm.quantile(0.95)) / g_norm.clamp_min(1e-8))[:, None]
                r_mag = Y[:4096, 17].abs().mean().item()
                # Convert raw reward std into Q_pay's normalized reward units: r_norm_scale ~= q_mag * (1 - gamma) / r_mag
                inv_sr = (q_mag * (1.0 - float(args.gamma))) / max(r_mag, 1e-6)
                sens_raw = (g_s.square() * belief.preq_scale[:17][None, :]).sum(-1) + (inv_sr ** 2) * belief.preq_scale[17]
                sens_clip = (g_s_clip.square() * belief.preq_scale[:17][None, :]).sum(-1) + (inv_sr ** 2) * belief.preq_scale[17]
                lev_g = belief.leverage(fmap(sr_g, a_g))
                lev_g_ood = belief.leverage(fmap(sr_g, torch.empty_like(a_g).uniform_(-1.0, 1.0)))
                sig_raw = (lev_g * sens_raw).sqrt()
                sig_clip = (lev_g * sens_clip).sqrt()
                # Lai scale: c=0.7, u = remaining steps / 1000
                u_rem = max(100.0, (8_000_000 - ck["global_step"]) / 1000.0)
                lai_in = 0.7 * torch.sqrt(2.0 * torch.log1p(u_rem * lev_g) * lev_g * sens_clip)
                lai_ood = 0.7 * torch.sqrt(2.0 * torch.log1p(u_rem * lev_g_ood) * lev_g_ood * sens_clip)
                r_norm_mag = max(q_mag * (1.0 - float(args.gamma)), 1e-6)

                # Check grad_a smoothness of sqrt(lev)
                sr_d = sr_g[:256]
                a_d = a_g[:256].detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    phi_d = fmap(sr_d, a_d)
                    v_d = torch.linalg.solve_triangular(belief.L, phi_d.T, upper=False)
                    sd_d = v_d.square().sum(0).clamp_min(1e-12).sqrt()
                    ga_sd = torch.autograd.grad(sd_d.sum(), a_d)[0]
                ga_norm = ga_sd.norm(dim=-1)

                print(
                    f"[{name} | absorbed={belief.n_obs:,}] "
                    f"G1: preq_z2={sc['med_z2_preq']:.2f} (mean={sc['mean_z2_preq']:.2f}, raw={sc['med_z2_raw']:.2f}), "
                    f"spearman={sc['spearman_lev_err2']:+.2f}, epi_frac={sc['epi_frac']:.2f}, "
                    f"R2(ds={sc['r2_ds']:.3f}, r={sc['r2_r']:.3f})"
                )
                print(
                    f"   G2 ActOOD: unif_ratio={np.median(lev_unif)/np.median(lev_in):.1f}x (AUROC={auroc(lev_unif, lev_in):.3f}) | "
                    f"pert0.5_ratio={np.median(lev_pert)/np.median(lev_in):.1f}x (AUROC={auroc(lev_pert, lev_in):.3f})"
                )
                print(
                    f"   G3 RegOOD: roll_ratio={np.median(lev_roll)/np.median(lev_in):.1f}x (AUROC={auroc(lev_roll, lev_in):.3f}) | "
                    f"lev_med={sc['lev_med']:.4e}"
                )
                print(
                    f"   G4 OPD: p99/p50 raw={float(sig_raw.quantile(0.99)/sig_raw.median()):.1f}, "
                    f"clip={float(sig_clip.quantile(0.99)/sig_clip.median()):.1f} | "
                    f"Lai/|r_norm| in={float(lai_in.median())/r_norm_mag:.3f}, ood={float(lai_ood.median())/r_norm_mag:.3f} | "
                    f"Lai/|Q| in={float(lai_in.median())/q_mag:.4f}, ood={float(lai_ood.median())/q_mag:.4f} | "
                    f"|grad_a sqrt(lev)| med={float(ga_norm.median()):.3f}, p99={float(ga_norm.quantile(0.99)):.3f}"
                )
            else:
                # Bootstrap calibration stats on first chunk before absorbing
                belief.absorb(S, A, Y)
                continue
            belief.absorb(S, A, Y)


if __name__ == "__main__":
    main()
