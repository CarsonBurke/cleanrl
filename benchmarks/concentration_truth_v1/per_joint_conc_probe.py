"""Per-joint MuJoCo concentration truth vs refit-critic A_crit[j] vs 16-episode IW g_IW[j].

Measurement only (no training). Tests on saved qsd_checkpoint_dense_v1 checkpoints:
  1. Per-joint MuJoCo truth dJ_true[j] +- SE from doubling ONLY joint j's Beta concentration (fixed mean).
  2. One-step critic predicted gain 100*G_hat[j] (PDL-scaled by 1/(1-gamma)) vs next-checkpoint refit critic
     100*G_real[j] and ratio A_crit[j] = G_real[j] / G_hat[j].
  3. 16-episode (1 rollout, T=512) episode-clustered IW score U_step[e,j] = mean_t A_{e,t} * dlogpi/dlogkappa_j
     (and whole-episode U_ep) to measure real online SNR = |mean| / SE.

Pre-registered guesses:
  - dim 3 (and dim 1) carry >60% of total per-joint MuJoCo sharpening gain dJ_true.
  - Refit-critic A_crit[j] stays ~0.7-1.2 across joints and fails to rank dJ_true / (100*G_hat) (Spearman r < 0.5).
  - Whole-episode IW SNR < 0.5; step-advantage IW SNR ~0.5-1.5, still too noisy on flat joints (dim 0, 2, 5).
"""
import sys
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
PAIRS = [
    ("checkpoint_0.5M.pt", "checkpoint_0.75M.pt"),
    ("checkpoint_1.5M.pt", "checkpoint_1.75M.pt"),
    ("checkpoint_2.75M.pt", "checkpoint_3M.pt"),
    ("checkpoint_5M.pt", "checkpoint_5.5M.pt"),
    ("checkpoint_7M.pt", "checkpoint_7.5M.pt"),
]


def load_ckpt(path, envs_cache):
    ck = torch.load(path, map_location="cuda", weights_only=False)
    args = SimpleNamespace(**ck["args"])
    if "envs" not in envs_cache:
        envs_cache["envs"] = make_training_env(args, "per_joint_conc_probe")
    agent = FastEnsAgent(envs_cache["envs"], args).cuda()
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return ck, args, agent


def heads_qbar(agent, args, obs, actions):
    _, *terms = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, obs, dtype=torch.float32)
    return eval_heads_from_terms(
        agent.fixed_encoder, agent.critic, actions, *terms, state_dim=17, zs_dim=args.zs_dim, dtype=torch.float32
    ).mean(-1)


def beta_score_log_kappa(u, alpha, beta):
    """Exact d log Beta(u; kappa*mu, kappa*(1-mu)) / d log kappa holding mu = alpha/(alpha+beta) fixed."""
    kappa = alpha + beta
    mu = alpha / kappa
    u_c = u.clamp(1e-6, 1.0 - 1e-6)
    return kappa * (
        torch.digamma(kappa)
        - mu * torch.digamma(alpha)
        - (1.0 - mu) * torch.digamma(beta)
        + mu * torch.log(u_c)
        + (1.0 - mu) * torch.log(1.0 - u_c)
    )


def run_pair(p_cur, p_nxt, envs_cache):
    ck, args, agent = load_ckpt(CKPT_DIR / p_cur, envs_cache)
    ck_n, args_n, agent_n = load_ckpt(CKPT_DIR / p_nxt, envs_cache)
    model = envs_cache["envs"]._bases[0].model
    gamma = float(args.gamma)
    scale_pdl = 1.0 / (1.0 - gamma)
    norm = lambda raw, who, c=ck: ((raw - c["obs_means"][who]) / c["obs_scales"][who]).clamp(-10, 10)
    draw = lambda a, b, shape=(): 2 * Beta(a, b).sample(shape).clamp(1e-6, 1 - 1e-6) - 1
    raw_all, who_all = ck["raw_observations"].float(), ck["env_ids"].flatten().long()
    name = f"{ck['global_step'] / 1e6:.2f}M -> {ck_n['global_step'] / 1e6:.2f}M"

    # Per-joint concentration & wall distance diagnostics
    obs_all = norm(raw_all, who_all)
    a_all, b_all = agent.policy(obs_all)
    kappa_dim = (a_all + b_all).mean(0).cpu().numpy()
    mu_all = a_all / (a_all + b_all)
    wall_dist = torch.minimum(mu_all, 1.0 - mu_all).mean(0).cpu().numpy()

    # 1. Per-joint MuJoCo truth: S=384 paired starts, H=400, 8 arms (base0, base1, j=0..5 x2)
    S, H, THREADS = 384, 400, 4
    R = 8
    pick = torch.randperm(len(raw_all), device="cuda")[:S]
    N = R * S
    who = who_all[pick].repeat(R)
    scale_mat = torch.ones((R, 6), device="cuda", dtype=torch.float32)
    for j in range(6):
        scale_mat[2 + j, j] = 2.0
    scale_env = scale_mat.repeat_interleave(S, dim=0)
    state = np.concatenate((np.zeros((N, 1)), raw_all[pick].repeat(R, 1).double().cpu().numpy()), 1)
    data = [mujoco.MjData(model) for _ in range(THREADS)]
    shards = np.array_split(np.arange(N), THREADS)
    warm, ret, dt = np.zeros((N, model.nv)), np.zeros(N), 5 * model.opt.timestep

    def go(i, ctrl):
        k = shards[i]
        out, _ = rollout.rollout(
            model, data[i], state[k], np.repeat(ctrl[k, None], 5, 1),
            initial_time=np.zeros((len(k), 1)), initial_warmstart=warm[k],
        )
        return k, out[:, -1]

    with ThreadPoolExecutor(THREADS) as pool:
        for t in range(H):
            obs = norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who)
            a, b = agent.policy(obs)
            act = draw(a * scale_env, b * scale_env).double().cpu().numpy()
            before = state[:, 0].copy()
            for k, out in pool.map(go, range(THREADS), [act] * THREADS):
                state[k] = out
            ret += (gamma ** t) * ((state[:, 0] - before) / dt - 0.1 * np.square(act).sum(1))

    ret_r = ret.reshape(R, S)
    ref_r = 0.5 * (ret_r[0] + ret_r[1])
    dj_true = np.array([(ret_r[2 + j] - ref_r).mean() for j in range(6)])
    dj_se = np.array([(ret_r[2 + j] - ref_r).std() / np.sqrt(S) for j in range(6)])
    null_diff = (ret_r[0] - ret_r[1]).mean()
    null_se = (ret_r[0] - ret_r[1]).std() / np.sqrt(S)

    # 2. Per-joint critic G_hat[j] vs refit-critic G_real[j] (paired non-j draws!)
    M, D = 2048, 64
    idx = torch.randperm(len(raw_all), device="cuda")[:M]
    raw_m, who_m = raw_all[idx], who_all[idx]
    obs_m = norm(raw_m, who_m, ck)
    obs_m_n = norm(raw_m, who_m, ck_n)
    a_m, b_m = agent.policy(obs_m)
    act_base = draw(a_m, b_m, (D,))  # [D, M, 6]
    # Evaluate in chunks of 512 states to stay tiny in VRAM
    q_base_t = torch.cat([heads_qbar(agent, args, obs_m[i:i+512], act_base[:, i:i+512]) for i in range(0, M, 512)], 1).double()
    q_base_n = torch.cat([heads_qbar(agent_n, args_n, obs_m_n[i:i+512], act_base[:, i:i+512]) for i in range(0, M, 512)], 1).double()
    g_hat = np.zeros(6)
    g_real = np.zeros(6)
    for j in range(6):
        act_j = act_base.clone()
        act_j[:, :, j] = 2 * Beta(2.0 * a_m[:, j], 2.0 * b_m[:, j]).sample((D,)).clamp(1e-6, 1 - 1e-6) - 1
        q_j_t = torch.cat([heads_qbar(agent, args, obs_m[i:i+512], act_j[:, i:i+512]) for i in range(0, M, 512)], 1).double()
        q_j_n = torch.cat([heads_qbar(agent_n, args_n, obs_m_n[i:i+512], act_j[:, i:i+512]) for i in range(0, M, 512)], 1).double()
        g_hat[j] = (q_j_t - q_base_t).mean().item()
        g_real[j] = (q_j_n - q_base_n).mean().item()
    a_crit = g_real / np.where(np.abs(g_hat) > 1e-9, g_hat, np.nan)
    true_over_hat = dj_true / np.where(np.abs(g_hat) > 1e-9, scale_pdl * g_hat, np.nan)
    rho_acrit = spearmanr(a_crit, true_over_hat).statistic

    # 3. 16-episode (1 rollout, T=512) episode-clustered IW score SNR
    E, T = 16, 512
    pick_e = torch.randperm(len(raw_all), device="cuda")[:E]
    who_e = who_all[pick_e]
    st_e = np.concatenate((np.zeros((E, 1)), raw_all[pick_e].double().cpu().numpy()), 1)
    warm_e = np.zeros((E, model.nv))
    dat_e = mujoco.MjData(model)
    rews_e = np.zeros((T, E), dtype=np.float64)
    vs_e = np.zeros((T + 1, E), dtype=np.float64)
    scores_e = np.zeros((T, E, 6), dtype=np.float64)
    for t in range(T):
        obs_e = norm(torch.as_tensor(st_e[:, 1:], device="cuda", dtype=torch.float32), who_e)
        a_e, b_e = agent.policy(obs_e)
        u_e = Beta(a_e, b_e).sample().clamp(1e-6, 1 - 1e-6)
        act_e = 2.0 * u_e - 1.0
        scores_e[t] = beta_score_log_kappa(u_e, a_e, b_e).double().cpu().numpy()
        vs_e[t] = heads_qbar(agent, args, obs_e, draw(a_e, b_e, (32,))).mean(0).double().cpu().numpy()
        ctrl = act_e.double().cpu().numpy()
        before = st_e[:, 0].copy()
        out, _ = rollout.rollout(
            model, dat_e, st_e, np.repeat(ctrl[:, None], 5, 1),
            initial_time=np.zeros((E, 1)), initial_warmstart=warm_e,
        )
        st_e = out[:, -1]
        rews_e[t] = (st_e[:, 0] - before) / dt - 0.1 * np.square(ctrl).sum(1)
    obs_end = norm(torch.as_tensor(st_e[:, 1:], device="cuda", dtype=torch.float32), who_e)
    a_end, b_end = agent.policy(obs_end)
    vs_e[T] = heads_qbar(agent, args, obs_end, draw(a_end, b_end, (32,))).mean(0).double().cpu().numpy()
    # Discounted return-to-go G_{t,e}
    G_e = np.zeros((T, E), dtype=np.float64)
    g_run = vs_e[T].copy()
    for t in range(T - 1, -1, -1):
        g_run = rews_e[t] + gamma * g_run
        G_e[t] = g_run
    adv_e = G_e - vs_e[:T]
    # PDL units for dJ / d(log kappa) at x2 (Delta log kappa = ln 2): ln(2) * (1/(1-gamma)) * mean_t (A_t * s_t)
    U_step = np.log(2.0) * scale_pdl * (adv_e[:, :, None] * scores_e).mean(axis=0)  # [E, 6]
    iw_step_mean = U_step.mean(axis=0)
    iw_step_se = U_step.std(axis=0, ddof=1) / np.sqrt(E)
    iw_step_snr = np.abs(iw_step_mean) / np.maximum(iw_step_se, 1e-9)
    # Whole-episode REINFORCE-style score
    G0_c = G_e[0] - G_e[0].mean()
    U_ep = np.log(2.0) * G0_c[:, None] * scores_e.sum(axis=0)
    iw_ep_mean = U_ep.mean(axis=0)
    iw_ep_se = U_ep.std(axis=0, ddof=1) / np.sqrt(E)
    iw_ep_snr = np.abs(iw_ep_mean) / np.maximum(iw_ep_se, 1e-9)

    print(f"\n=== {name} | ref_ret={ref_r.mean():.1f} | null={null_diff:+.2f}+-{null_se:.2f} | score_mean_abs={np.abs(scores_e.mean((0,1))).max():.3f} ===")
    print("dim |  kappa  wall | dJ_true +- SE    | 100*Ghat 100*Greal  A_crit  true/hat | IW_step +- SE   (SNR) | IW_ep_SNR")
    for j in range(6):
        print(
            f" {j}  | {kappa_dim[j]:6.1f} {wall_dist[j]:.3f} | "
            f"{dj_true[j]:+7.2f} +-{dj_se[j]:5.2f} | "
            f"{scale_pdl*g_hat[j]:+8.2f} {scale_pdl*g_real[j]:+9.2f}  {a_crit[j]:6.2f}  {true_over_hat[j]:8.2f} | "
            f"{iw_step_mean[j]:+7.2f} +-{iw_step_se[j]:6.2f} ({iw_step_snr[j]:4.2f}) | {iw_ep_snr[j]:5.2f}"
        )
    print(f"    sum(dJ_true)={dj_true.sum():+.2f} | sum(100*Ghat)={scale_pdl*g_hat.sum():+.2f} | Spearman(A_crit, true/hat)={rho_acrit:+.2f}")


def main():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    torch.manual_seed(1)
    np.random.seed(1)
    torch.cuda.set_per_process_memory_fraction(0.20)
    torch.set_grad_enabled(False)
    envs_cache = {}
    for p_cur, p_nxt in PAIRS:
        run_pair(p_cur, p_nxt, envs_cache)


if __name__ == "__main__":
    main()
