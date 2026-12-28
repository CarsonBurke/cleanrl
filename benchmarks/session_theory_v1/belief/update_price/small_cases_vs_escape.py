"""Saved-lives audit: Are there small within-way cases as far behind habit as the escape? (Lead b9abe6cd).

Corpus: all 33 untouched non-handover 100-ep lives of the v5 Q-critic family (12 settings, seed=1).
Meanings, scales (S1, S1_B, S2, S3), anti-drift controls (A-pure vs A-drift, toward vs away),
and blind guesses pre-registered in /var/tmp/oab/neon/reply_b9ab_prereg.md BEFORE running.

Includes two mandatory unit tests run before real data:
  UT1: Pure steady drift + i.i.d. act noise null -> verifies A-pure toward/away ~ 1 while naive A is drift-skewed.
  UT2: Planted behind-habit local innovation (z1=-2, z100=-2, later gain=+50) -> verifies exact recovery.
"""
import glob
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime

LEAD = "/var/tmp/oab/lead"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

K_PRE = 24
K_SAME = 16
T_MAX = 900  # t in 0..899 so R_100 stays strictly inside one episode
D_GATE = 0.50
NMS_RAD = 0.35


def config_group(name: str) -> str:
    for sfx in ("_n0", "_n1", "_n2", "_n3", "_nudge0", "_nudge1", "_nudge2", "_nudge3"):
        if name.endswith(sfx):
            return name[: -len(sfx)]
    return name


def short_life_name(dname: str) -> str:
    return (
        dname.replace("one_life_neural_v5_lives_", "")
        .replace("one_life_windows_v3_windows_v3_", "w3_")
        .replace("one_life_windows_v5_windows_v5_", "w5_")
        .replace("one_life_", "")
        .replace("_s1_std0.1", "")
    )


def classify_episode(S_ep: np.ndarray) -> dict:
    p = S_ep[:, 1]
    c = np.cos(p)
    deg = np.degrees(np.arctan2(np.sin(p), c))
    up_mask = c >= 0.0
    lvl_mask = c >= 0.5
    up_frac = float(up_mask.mean())
    lvl_frac = float(lvl_mask.mean())
    bk_frac = float((~up_mask).mean())
    vx = float(S_ep[:, 8].mean())
    # Longest upright stretch with >= 50 turns at mean vx >= 0.5
    max_up_run = 0
    max_up_run_vx = 0.0
    cur = 0
    start = 0
    for i in range(len(up_mask)):
        if up_mask[i]:
            if cur == 0:
                start = i
            cur += 1
        else:
            if cur > max_up_run:
                max_up_run = cur
                max_up_run_vx = float(S_ep[start:i, 8].mean())
            cur = 0
    if cur > max_up_run:
        max_up_run = cur
        max_up_run_vx = float(S_ep[start:len(up_mask), 8].mean())

    if bk_frac >= 0.50:
        cls = "on_back"
    elif lvl_frac >= 0.50 and vx >= 1.0:
        cls = "level_run"
    elif up_frac >= 0.50 and vx >= 1.0:
        cls = "tilted_run"
    else:
        cls = "upright_slow"
    return dict(
        cls=cls, up_frac=up_frac, lvl_frac=lvl_frac, bk_frac=bk_frac,
        vx=vx, deg_med=float(np.median(deg)),
        max_up_run=max_up_run, max_up_run_vx=max_up_run_vx,
    )


def classify_life_end(S: np.ndarray, er: np.ndarray) -> str:
    S80 = S[80000:100000]
    ang = np.arctan2(np.sin(S80[:, 1]), np.cos(S80[:, 1]))
    deg = np.degrees(ang)
    bk80 = float((np.cos(ang) < 0.0).mean())
    ret80 = float(er[80:100].mean())
    if bk80 >= 0.5:
        return "broken_back" if ret80 < 800.0 else "on_back"
    if float(np.median(deg)) > 35.0:
        return "nose_tilted"
    return "level"


def compute_r100(R: np.ndarray) -> np.ndarray:
    """R: (E, 1000) -> R100: (E, 900) where R100[e, t] = sum_{j=0}^{99} R[e, t+j]."""
    E, T = R.shape
    cs = np.concatenate([np.zeros((E, 1), dtype=np.float64), np.cumsum(R, axis=1, dtype=np.float64)], axis=1)
    return (cs[:, 100 : T_MAX + 100] - cs[:, :T_MAX]).astype(np.float32)


@torch.no_grad()
def knn_query_gpu(
    q_s: torch.Tensor,      # (Nq, 17) standardized
    q_up: torch.Tensor,     # (Nq,) bool cos(pitch) >= 0
    ref_s: torch.Tensor,    # (Nr, 17) standardized
    ref_up: torch.Tensor,   # (Nr,) bool
    ref_a: torch.Tensor,    # (Nr, 6)
    ref_r1: torch.Tensor,   # (Nr,)
    ref_r100: torch.Tensor, # (Nr,)
    k: int,
    exclude_mask: torch.Tensor | None = None,  # (Nq, Nr) bool True = forbidden
):
    """Exact batched k-NN in standardized R^17 restricted to same posture sign."""
    # Squared normalized distance: ||s - s'||^2 / 17
    d2 = torch.cdist(q_s, ref_s, p=2.0).pow(2) / 17.0
    mismatch = q_up[:, None] != ref_up[None, :]
    d2 = d2.masked_fill(mismatch, 1e9)
    if exclude_mask is not None:
        d2 = d2.masked_fill(exclude_mask, 1e9)
    n_avail = (d2 < 1e8).sum(dim=1)
    k_eff = min(k, ref_s.shape[0])
    vals, idx = torch.topk(d2, k=k_eff, dim=1, largest=False)
    d_med = vals.sqrt().median(dim=1).values
    valid = (n_avail >= k_eff) & (d_med < 1e3)

    a_nb = ref_a[idx]         # (Nq, k, 6)
    r1_nb = ref_r1[idx]       # (Nq, k)
    r100_nb = ref_r100[idx]   # (Nq, k)

    h_mean = a_nb.mean(dim=1)  # (Nq, 6)
    act_sd = ((a_nb - h_mean[:, None, :]).pow(2).mean(dim=(1, 2))).sqrt()  # (Nq,) rms per joint
    r1_mean = r1_nb.mean(dim=1)
    r1_sd = r1_nb.std(dim=1, unbiased=True)
    r100_mean = r100_nb.mean(dim=1)
    r100_sd = r100_nb.std(dim=1, unbiased=True)
    return dict(
        d_med=d_med, valid=valid, h=h_mean, act_sd=act_sd,
        r1_mean=r1_mean, r1_sd=r1_sd, r100_mean=r100_mean, r100_sd=r100_sd,
    )


@torch.no_grad()
def compute_pre_spreads(
    S_t: torch.Tensor, A_t: torch.Tensor, R1_t: torch.Tensor, R100_t: torch.Tensor, UP_t: torch.Tensor,
    pre_eps: list[int],
):
    """
    Compute causal state scale and leave-own-episode-out residual spreads on W_pre:
      - sigma_1, sigma_100 (Scale S1: turn-level local residual RMS on valid d_NN<=0.50 turns)
      - sigma_1_cl, sigma_100_cl (Scale S1_B: 16-visit cluster-averaged residual RMS)
      - glob_r1_mean/sd, glob_r100_mean/sd (Scale S3: life-global prior-window mean & SD)
    """
    idx_e = torch.tensor(pre_eps, device=DEV, dtype=torch.long)
    s_pre = S_t[idx_e].reshape(-1, 17)
    r1_pre = R1_t[idx_e].reshape(-1)
    r100_pre = R100_t[idx_e].reshape(-1)
    scale = s_pre.std(dim=0, unbiased=True).clamp(min=1e-2)

    glob_r1_mean = float(r1_pre.mean().item())
    glob_r1_sd = float(r1_pre.std(unbiased=True).clamp(min=1e-6).item())
    glob_r100_mean = float(r100_pre.mean().item())
    glob_r100_sd = float(r100_pre.std(unbiased=True).clamp(min=1e-6).item())

    res1_all, res100_all = [], []
    res1_cl_all, res100_cl_all = [], []
    t_idx = torch.arange(T_MAX, device=DEV)
    self_excl = (t_idx[:, None] - t_idx[None, :]).abs() <= 20

    for ep in pre_eps:
        q_s = S_t[ep] / scale
        q_up = UP_t[ep]
        others = [p for p in pre_eps if p != ep]
        if len(others) >= 1:
            o_idx = torch.tensor(others, device=DEV, dtype=torch.long)
            ref_s = S_t[o_idx].reshape(-1, 17) / scale
            ref_up = UP_t[o_idx].reshape(-1)
            ref_a = A_t[o_idx].reshape(-1, 6)
            ref_r1 = R1_t[o_idx].reshape(-1)
            ref_r100 = R100_t[o_idx].reshape(-1)
            excl = None
        else:
            # e == 1 fallback: leave-|t'-t|<=50-out within ep 0
            ref_s = q_s
            ref_up = q_up
            ref_a = A_t[ep]
            ref_r1 = R1_t[ep]
            ref_r100 = R100_t[ep]
            excl = (t_idx[:, None] - t_idx[None, :]).abs() <= 50

        nb = knn_query_gpu(q_s, q_up, ref_s, ref_up, ref_a, ref_r1, ref_r100, K_PRE, exclude_mask=excl)
        ok = nb["valid"] & (nb["d_med"] <= D_GATE)
        if ok.any():
            res1_all.append(R1_t[ep][ok] - nb["r1_mean"][ok])
            res100_all.append(R100_t[ep][ok] - nb["r100_mean"][ok])

        # Cluster-level (16-visit within-episode average vs leave-ep-out pre average)
        nb_same = knn_query_gpu(q_s, q_up, q_s, q_up, A_t[ep], R1_t[ep], R100_t[ep], K_SAME, exclude_mask=self_excl)
        ok_cl = ok & nb_same["valid"] & (nb_same["d_med"] <= D_GATE)
        if ok_cl.any():
            res1_cl_all.append(nb_same["r1_mean"][ok_cl] - nb["r1_mean"][ok_cl])
            res100_cl_all.append(nb_same["r100_mean"][ok_cl] - nb["r100_mean"][ok_cl])

    if res1_all:
        r1c = torch.cat(res1_all)
        r100c = torch.cat(res100_all)
        sigma_1 = float(r1c.pow(2).mean().sqrt().clamp(min=1e-6).item())
        sigma_100 = float(r100c.pow(2).mean().sqrt().clamp(min=1e-6).item())
    else:
        sigma_1 = glob_r1_sd
        sigma_100 = glob_r100_sd

    if res1_cl_all:
        r1clc = torch.cat(res1_cl_all)
        r100clc = torch.cat(res100_cl_all)
        sigma_1_cl = float(r1clc.pow(2).mean().sqrt().clamp(min=1e-6).item())
        sigma_100_cl = float(r100clc.pow(2).mean().sqrt().clamp(min=1e-6).item())
    else:
        sigma_1_cl = sigma_1
        sigma_100_cl = sigma_100

    return dict(
        scale=scale,
        sigma_1=sigma_1, sigma_100=sigma_100,
        sigma_1_cl=sigma_1_cl, sigma_100_cl=sigma_100_cl,
        glob_r1_mean=glob_r1_mean, glob_r1_sd=glob_r1_sd,
        glob_r100_mean=glob_r100_mean, glob_r100_sd=glob_r100_sd,
    )


def analyze_episode_small_cases(
    S_t: torch.Tensor, A_t: torch.Tensor, R1_t: torch.Tensor, R100_t: torch.Tensor, UP_t: torch.Tensor,
    er: np.ndarray, e: int,
    w_pre_len: int = 5, post1_range: tuple[int, int] = (2, 7), post2_range: tuple[int, int] = (12, 22),
):
    """Scan one episode e for Type A (single-turn, split A-pure/A-drift + away control) & Type B (local cluster)."""
    pre_eps = list(range(e - w_pre_len, e))
    p1_eps = list(range(e + post1_range[0], e + post1_range[1]))
    p2_eps = list(range(e + post2_range[0], e + post2_range[1]))
    sp = compute_pre_spreads(S_t, A_t, R1_t, R100_t, UP_t, pre_eps)
    scale = sp["scale"]

    q_s = S_t[e] / scale
    q_up = UP_t[e]

    def stack_window(eps, parity: int | None = None):
        idx = torch.tensor(eps, device=DEV, dtype=torch.long)
        S_w = S_t[idx]
        U_w = UP_t[idx]
        A_w = A_t[idx]
        R1_w = R1_t[idx]
        R100_w = R100_t[idx]
        if parity is not None:
            S_w = S_w[:, parity::2]
            U_w = U_w[:, parity::2]
            A_w = A_w[:, parity::2]
            R1_w = R1_w[:, parity::2]
            R100_w = R100_w[:, parity::2]
        return (
            S_w.reshape(-1, 17) / scale,
            U_w.reshape(-1),
            A_w.reshape(-1, 6),
            R1_w.reshape(-1),
            R100_w.reshape(-1),
        )

    # Disjoint split of W_pre (even vs odd turns) so u = a - h_pre_A and Delta = h_post - h_pre_B
    # share ZERO estimation noise (eliminates positive shared-baseline bias!).
    nb_pre = knn_query_gpu(q_s, q_up, *stack_window(pre_eps), K_PRE)
    nb_preA = knn_query_gpu(q_s, q_up, *stack_window(pre_eps, parity=0), K_PRE // 2)
    nb_preB = knn_query_gpu(q_s, q_up, *stack_window(pre_eps, parity=1), K_PRE // 2)
    nb_p1 = knn_query_gpu(q_s, q_up, *stack_window(p1_eps), K_PRE)
    nb_p2 = knn_query_gpu(q_s, q_up, *stack_window(p2_eps), K_PRE)

    t_idx = torch.arange(T_MAX, device=DEV)
    excl_same = (t_idx[:, None] - t_idx[None, :]).abs() <= 20
    nb_same = knn_query_gpu(q_s, q_up, q_s, q_up, A_t[e], R1_t[e], R100_t[e], K_SAME, exclude_mask=excl_same)
    # Disjoint split of ep e (even vs odd turns) so u_s = a_t - h_same_A and d_e = h_post - h_same_B
    # share ZERO turns and ZERO estimation noise!
    ev_idx = torch.arange(0, T_MAX, 2, device=DEV)
    od_idx = torch.arange(1, T_MAX, 2, device=DEV)
    excl_ev = (t_idx[:, None] - ev_idx[None, :]).abs() <= 20
    excl_od = (t_idx[:, None] - od_idx[None, :]).abs() <= 20
    nb_sameA = knn_query_gpu(q_s, q_up, q_s[ev_idx], q_up[ev_idx], A_t[e, ev_idx], R1_t[e, ev_idx], R100_t[e, ev_idx], K_SAME // 2, exclude_mask=excl_ev)
    nb_sameB = knn_query_gpu(q_s, q_up, q_s[od_idx], q_up[od_idx], A_t[e, od_idx], R1_t[e, od_idx], R100_t[e, od_idx], K_SAME // 2, exclude_mask=excl_od)

    same_place = (
        nb_pre["valid"] & nb_preA["valid"] & nb_preB["valid"] & nb_p1["valid"] & nb_p2["valid"]
        & (nb_pre["d_med"] <= D_GATE) & (nb_p1["d_med"] <= D_GATE) & (nb_p2["d_med"] <= D_GATE)
    )

    # Background global trend between W_pre and W_post2
    pre_r100_glob = float(R100_t[torch.tensor(pre_eps, device=DEV)].mean().item())
    p2_r100_glob = float(R100_t[torch.tensor(p2_eps, device=DEV)].mean().item())
    bg_trend_100 = p2_r100_glob - pre_r100_glob
    g_ep = float(er[p2_eps].mean() - er[pre_eps].mean())

    # Move tensors to CPU numpy for clean case selection & deduplication
    a_e = A_t[e].cpu().numpy()
    r1_e = R1_t[e].cpu().numpy()
    r100_e = R100_t[e].cpu().numpy()
    qs_np = q_s.cpu().numpy()
    sp_ok = same_place.cpu().numpy()

    h_pre = nb_pre["h"].cpu().numpy()
    h_preA = nb_preA["h"].cpu().numpy()
    h_preB = nb_preB["h"].cpu().numpy()
    act_sd_pre = nb_pre["act_sd"].cpu().numpy()
    r1_pre = nb_pre["r1_mean"].cpu().numpy()
    r1_sd_pre = nb_pre["r1_sd"].cpu().numpy()
    r100_pre = nb_pre["r100_mean"].cpu().numpy()
    r100_sd_pre = nb_pre["r100_sd"].cpu().numpy()

    h_p1 = nb_p1["h"].cpu().numpy()
    h_p2 = nb_p2["h"].cpu().numpy()
    r1_p2 = nb_p2["r1_mean"].cpu().numpy()
    r100_p2 = nb_p2["r100_mean"].cpu().numpy()

    same_ok = (nb_same["valid"] & nb_sameA["valid"] & nb_sameB["valid"] & (nb_same["d_med"] <= D_GATE)).cpu().numpy()
    h_same = nb_same["h"].cpu().numpy()
    h_sameA = nb_sameA["h"].cpu().numpy()
    h_sameB = nb_sameB["h"].cpu().numpy()
    act_sd_same = nb_same["act_sd"].cpu().numpy()
    r1_same = nb_same["r1_mean"].cpu().numpy()
    r100_same = nb_same["r100_mean"].cpu().numpy()

    # Use split-baseline h_preA for u, h_preB for Delta (zero shared estimation noise!)
    d1_vec = h_p1 - h_preB
    d2_vec = h_p2 - h_preB
    d2_norm = np.linalg.norm(d2_vec, axis=1) + 1e-12

    # --- TYPE A (single-turn vs h_preA, split A-pure / A-drift, plus symmetric away control) ---
    u = a_e - h_preA
    u_norm = np.linalg.norm(u, axis=1)
    u_rms = u_norm / math.sqrt(6.0)
    u_hat = u / (u_norm[:, None] + 1e-12)
    proj1 = np.sum(d1_vec * u_hat, axis=1)
    proj2 = np.sum(d2_vec * u_hat, axis=1)
    cos2 = proj2 / d2_norm

    dep_A = sp_ok & (u_rms >= np.maximum(0.20, 2.0 * act_sd_pre))
    tow_A = dep_A & (proj1 >= 0.30 * u_norm) & (proj2 >= 0.30 * u_norm) & (cos2 >= 0.50)
    awy_A = dep_A & (proj1 <= -0.30 * u_norm) & (proj2 <= -0.30 * u_norm) & (cos2 <= -0.50)

    # Pure single-turn departure vs same-episode habit (strictly drift- & noise-symmetric!)
    # u_s uses h_sameA (even turns), Delta_from_e uses h_sameB (odd turns): ZERO shared turns!
    u_s = a_e - h_sameA
    us_norm = np.linalg.norm(u_s, axis=1)
    us_rms = us_norm / math.sqrt(6.0)
    us_hat = u_s / (us_norm[:, None] + 1e-12)
    d1_e = h_p1 - h_sameB
    d2_e = h_p2 - h_sameB
    d2_e_norm = np.linalg.norm(d2_e, axis=1) + 1e-12
    proj1_s = np.sum(d1_e * us_hat, axis=1)
    proj2_s = np.sum(d2_e * us_hat, axis=1)
    cos2_s = proj2_s / d2_e_norm

    pure_dep = sp_ok & same_ok & (us_rms >= np.maximum(0.18, 1.8 * act_sd_same))
    tow_Apure = pure_dep & (proj1_s >= 0.25 * us_norm) & (proj2_s >= 0.25 * us_norm) & (cos2_s >= 0.50)
    awy_Apure = pure_dep & (proj1_s <= -0.25 * us_norm) & (proj2_s <= -0.25 * us_norm) & (cos2_s <= -0.50)
    tow_Adrift = tow_A & (~tow_Apure)

    def pack_turn_cases(mask: np.ndarray, rank_arr: np.ndarray) -> list[dict]:
        """Deduplicate to at most 1 turn per 100-turn block (picking largest rank_arr in block)."""
        out = []
        for blk in range(0, T_MAX, 100):
            idxs = np.where(mask[blk : blk + 100])[0] + blk
            if len(idxs) == 0:
                continue
            t = int(idxs[np.argmax(rank_arr[idxs])])
            d1_raw = float(r1_e[t] - r1_pre[t])
            d100_raw = float(r100_e[t] - r100_pre[t])
            sd1_loc = max(float(r1_sd_pre[t]), 0.1 * sp["sigma_1"])
            sd100_loc = max(float(r100_sd_pre[t]), 0.1 * sp["sigma_100"])
            g100_loc = float(r100_p2[t] - r100_pre[t])
            out.append(dict(
                e=e, t=t, u_rms=float(u_rms[t]), us_rms=float(us_rms[t]),
                cos2=float(cos2[t]), proj2_frac=float(proj2[t] / (u_norm[t] + 1e-12)),
                d1=d1_raw, d100=d100_raw,
                z1_S1=d1_raw / sp["sigma_1"], z100_S1=d100_raw / sp["sigma_100"],
                z1_S2=d1_raw / sd1_loc, z100_S2=d100_raw / sd100_loc,
                z1_S3=(float(r1_e[t]) - sp["glob_r1_mean"]) / sp["glob_r1_sd"],
                z100_S3=(float(r100_e[t]) - sp["glob_r100_mean"]) / sp["glob_r100_sd"],
                g1_loc=float(r1_p2[t] - r1_pre[t]),
                g100_loc=g100_loc,
                g100_excess=g100_loc - bg_trend_100,
                g_ep=g_ep,
            ))
        return out

    # --- TYPE B (episode-level local cluster shift h_same - h_preA, NMS-deduplicated in state space) ---
    u_ep = h_same - h_preA
    uep_norm = np.linalg.norm(u_ep, axis=1)
    uep_rms = uep_norm / math.sqrt(6.0)
    uep_hat = u_ep / (uep_norm[:, None] + 1e-12)
    p1_ep = np.sum(d1_vec * uep_hat, axis=1)
    p2_ep = np.sum(d2_vec * uep_hat, axis=1)
    cos2_ep = p2_ep / d2_norm

    cand_B = (
        sp_ok & same_ok
        & (uep_rms >= 0.15)
        & (p1_ep >= 0.50 * uep_norm)
        & (p2_ep >= 0.50 * uep_norm)
        & (cos2_ep >= 0.50)
    )
    cand_B_away = (
        sp_ok & same_ok
        & (uep_rms >= 0.15)
        & (p1_ep <= -0.50 * uep_norm)
        & (p2_ep <= -0.50 * uep_norm)
        & (cos2_ep <= -0.50)
    )

    def pack_cluster_cases(mask: np.ndarray) -> list[dict]:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return []
        order = idxs[np.argsort(-uep_rms[idxs])]
        kept_pts = []
        out = []
        for t in order:
            t = int(t)
            pt = qs_np[t]
            if kept_pts:
                dists = np.sqrt(np.mean((np.stack(kept_pts) - pt) ** 2, axis=1))
                if float(dists.min()) < NMS_RAD:
                    continue
            kept_pts.append(pt)
            d1_raw = float(r1_same[t] - r1_pre[t])
            d100_raw = float(r100_same[t] - r100_pre[t])
            sd1_loc = max(float(r1_sd_pre[t]), 0.1 * sp["sigma_1"])
            sd100_loc = max(float(r100_sd_pre[t]), 0.1 * sp["sigma_100"])
            g100_loc = float(r100_p2[t] - r100_pre[t])
            out.append(dict(
                e=e, t=t, u_rms=float(uep_rms[t]),
                cos2=float(cos2_ep[t]), proj2_frac=float(p2_ep[t] / (uep_norm[t] + 1e-12)),
                d1=d1_raw, d100=d100_raw,
                z1_S1=d1_raw / sp["sigma_1"], z100_S1=d100_raw / sp["sigma_100"],
                z1_S1B=d1_raw / sp["sigma_1_cl"], z100_S1B=d100_raw / sp["sigma_100_cl"],
                z1_S2=d1_raw / sd1_loc, z100_S2=d100_raw / sd100_loc,
                z1_S3=(float(r1_same[t]) - sp["glob_r1_mean"]) / sp["glob_r1_sd"],
                z100_S3=(float(r100_same[t]) - sp["glob_r100_mean"]) / sp["glob_r100_sd"],
                g1_loc=float(r1_p2[t] - r1_pre[t]),
                g100_loc=g100_loc,
                g100_excess=g100_loc - bg_trend_100,
                g_ep=g_ep,
            ))
        return out

    return dict(
        A_tow=pack_turn_cases(tow_A, u_rms),
        A_awy=pack_turn_cases(awy_A, u_rms),
        Apure_tow=pack_turn_cases(tow_Apure, us_rms),
        Apure_awy=pack_turn_cases(awy_Apure, us_rms),
        Adrift_tow=pack_turn_cases(tow_Adrift, u_rms),
        B_tow=pack_cluster_cases(cand_B),
        B_awy=pack_cluster_cases(cand_B_away),
        n_valid_turns=int(sp_ok.sum()),
        n_dep_A=int(dep_A.sum()),
        n_pure_dep=int(pure_dep.sum()),
    )


def analyze_escape_episode(
    S_t: torch.Tensor, A_t: torch.Tensor, R1_t: torch.Tensor, R100_t: torch.Tensor, UP_t: torch.Tensor,
    er: np.ndarray, e: int,
):
    """Put a first upright episode e (>= 1) on the EXACT same scales S1, S1_B, S2, S3."""
    pre_eps = list(range(max(0, e - 5), e))
    p2_eps = list(range(min(e + 12, 90), min(e + 22, 100)))
    sp = compute_pre_spreads(S_t, A_t, R1_t, R100_t, UP_t, pre_eps)
    scale = sp["scale"]

    q_s = S_t[e] / scale
    q_up = UP_t[e]
    idx_pre = torch.tensor(pre_eps, device=DEV, dtype=torch.long)
    ref_s = S_t[idx_pre].reshape(-1, 17) / scale
    ref_up = UP_t[idx_pre].reshape(-1)
    ref_a = A_t[idx_pre].reshape(-1, 6)
    ref_r1 = R1_t[idx_pre].reshape(-1)
    ref_r100 = R100_t[idx_pre].reshape(-1)

    nb_pre = knn_query_gpu(q_s, q_up, ref_s, ref_up, ref_a, ref_r1, ref_r100, K_PRE)

    idx_p2 = torch.tensor(p2_eps, device=DEV, dtype=torch.long)
    nb_p2 = knn_query_gpu(
        q_s, q_up,
        S_t[idx_p2].reshape(-1, 17) / scale, UP_t[idx_p2].reshape(-1),
        A_t[idx_p2].reshape(-1, 6), R1_t[idx_p2].reshape(-1), R100_t[idx_p2].reshape(-1), K_PRE,
    )

    r1_e = R1_t[e].cpu().numpy()
    r100_e = R100_t[e].cpu().numpy()
    a_e = A_t[e].cpu().numpy()
    h_pre = nb_pre["h"].cpu().numpy()
    h_p2 = nb_p2["h"].cpu().numpy()
    r1_pre = nb_pre["r1_mean"].cpu().numpy()
    r1_sd_pre = nb_pre["r1_sd"].cpu().numpy()
    r100_pre = nb_pre["r100_mean"].cpu().numpy()
    r100_sd_pre = nb_pre["r100_sd"].cpu().numpy()
    r100_p2 = nb_p2["r100_mean"].cpu().numpy()
    d_pre = nb_pre["d_med"].cpu().numpy()
    v_pre = nb_pre["valid"].cpu().numpy()

    # Opening turns t = 0..20 (all starts are upright!)
    op = slice(0, 21)
    op_ok = v_pre[op] & (d_pre[op] <= D_GATE)
    d1_op = r1_e[op] - r1_pre[op]
    d100_op = r100_e[op] - r100_pre[op]
    sd1_op = np.maximum(r1_sd_pre[op], 0.1 * sp["sigma_1"])
    sd100_op = np.maximum(r100_sd_pre[op], 0.1 * sp["sigma_100"])

    # Act shift at opening (mean over t=0..20)
    u_op = a_e[op] - h_pre[op]
    u_op_rms = float(np.sqrt(np.mean(u_op ** 2)))
    d2_op = h_p2[op] - h_pre[op]
    cos2_op = float(np.sum(u_op * d2_op) / (np.linalg.norm(u_op) * np.linalg.norm(d2_op) + 1e-12))

    # Whole episode t = 0..899
    all_ok = v_pre & (d_pre <= D_GATE)
    z1_S3_all = (r1_e - sp["glob_r1_mean"]) / sp["glob_r1_sd"]
    z100_S3_all = (r100_e - sp["glob_r100_mean"]) / sp["glob_r100_sd"]
    z1_S1_all = (r1_e - r1_pre) / sp["sigma_1"]
    z100_S1_all = (r100_e - r100_pre) / sp["sigma_100"]

    ep_pre_mean = float(er[pre_eps].mean())
    ep_pre_sd = float(er[pre_eps].std(ddof=1)) if len(pre_eps) >= 2 else float("nan")
    ep_z_S4 = float((er[e] - ep_pre_mean) / ep_pre_sd) if (len(pre_eps) >= 2 and ep_pre_sd > 1e-6) else float("nan")
    g_ep = float(er[p2_eps].mean() - ep_pre_mean)

    return dict(
        e=e, n_pre=len(pre_eps), ep_ret=float(er[e]), pre_ret=ep_pre_mean, post2_ret=float(er[p2_eps].mean()),
        g_ep=g_ep, ep_z_S4=ep_z_S4,
        op_cov=float(op_ok.mean()), op_d_med=float(np.median(d_pre[op])),
        all_cov=float(all_ok.mean()), all_d_med=float(np.median(d_pre)),
        u_op_rms=u_op_rms, cos2_op=cos2_op,
        # Opening t=0..20 metrics (on S1, S1_B, S2, S3)
        op_z1_S1_mean=float(np.mean(d1_op) / sp["sigma_1"]),
        op_z100_S1_mean=float(np.mean(d100_op) / sp["sigma_100"]),
        op_z100_S1_min=float(np.min(d100_op) / sp["sigma_100"]),
        op_z1_S1B=float(np.mean(d1_op) / sp["sigma_1_cl"]),
        op_z100_S1B=float(np.mean(d100_op) / sp["sigma_100_cl"]),
        op_z1_S2_mean=float(np.mean(d1_op / sd1_op)),
        op_z100_S2_mean=float(np.mean(d100_op / sd100_op)),
        op_z100_S3_mean=float(np.mean(z100_S3_all[op])),
        op_g100_loc=float(np.mean(r100_p2[op] - r100_pre[op])),
        # Whole episode t=0..899 metrics
        all_z1_S3_mean=float(np.mean(z1_S3_all)),
        all_z100_S3_mean=float(np.mean(z100_S3_all)),
        all_z100_S3_p10=float(np.percentile(z100_S3_all, 10)),
        all_z100_S3_min=float(np.min(z100_S3_all)),
        all_z1_S1_on_sup=float(np.mean(z1_S1_all[all_ok])) if all_ok.any() else float("nan"),
        all_z100_S1_on_sup=float(np.mean(z100_S1_all[all_ok])) if all_ok.any() else float("nan"),
        sigma_1=sp["sigma_1"], sigma_100=sp["sigma_100"], sigma_100_cl=sp["sigma_100_cl"],
    )


def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================")
    rng = np.random.default_rng(42)
    E = 35
    # UT1: Pure steady policy drift + i.i.d. act noise, rewards purely random N(0, 1)
    # Every episode visits a clean 17D cycle of 20 phases (repeated 50x per ep)
    phases = np.arange(1000) % 20
    phase_centers = rng.normal(0, 1.0, size=(20, 17)).astype(np.float32)
    phase_centers[:, 1] = 0.0  # upright cos(0)=1
    S = phase_centers[phases][None, :, :] + rng.normal(0, 0.05, size=(E, 1000, 17)).astype(np.float32)
    S[:, :, 1] = 0.0
    drift_dir = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
    # Drift rate 0.04/ep -> between W_pre=[5..9] (avg 7) and e=10 is 0.12, and post2=[22..31] (avg 26.5) is +0.78!
    A = np.zeros((E, 1000, 6), dtype=np.float32)
    for ep in range(E):
        A[ep] = (0.04 * ep) * drift_dir[None, :] + rng.normal(0, 0.10, size=(1000, 6)).astype(np.float32)
    R = rng.normal(1.0, 0.5, size=(E, 1000)).astype(np.float32)
    R100 = compute_r100(R)
    er = R.sum(axis=1)

    S_t = torch.from_numpy(S[:, :T_MAX]).to(DEV)
    A_t = torch.from_numpy(A[:, :T_MAX]).to(DEV)
    R1_t = torch.from_numpy(R[:, :T_MAX]).to(DEV)
    R100_t = torch.from_numpy(R100).to(DEV)
    UP_t = torch.cos(S_t[:, :, 1]) >= 0.0

    # Pool across 20 episodes (E=50) so binomial counts in UT1 have ~15 expected hits per side
    E1 = 50
    S1 = phase_centers[phases][None, :, :] + rng.normal(0, 0.05, size=(E1, 1000, 17)).astype(np.float32)
    S1[:, :, 1] = 0.0
    A1 = np.zeros((E1, 1000, 6), dtype=np.float32)
    for ep in range(E1):
        A1[ep] = (0.04 * ep) * drift_dir[None, :] + rng.normal(0, 0.10, size=(1000, 6)).astype(np.float32)
    R1 = rng.normal(1.0, 0.5, size=(E1, 1000)).astype(np.float32)
    R100_1 = compute_r100(R1)
    er1 = R1.sum(axis=1)
    S1_t = torch.from_numpy(S1[:, :T_MAX]).to(DEV)
    A1_t = torch.from_numpy(A1[:, :T_MAX]).to(DEV)
    R1_t = torch.from_numpy(R1[:, :T_MAX]).to(DEV)
    R100_1t = torch.from_numpy(R100_1).to(DEV)
    UP1_t = torch.cos(S1_t[:, :, 1]) >= 0.0

    n_A_tow = n_A_awy = n_Ap_tow = n_Ap_awy = 0
    for e in range(8, 28):
        res = analyze_episode_small_cases(S1_t, A1_t, R1_t, R100_1t, UP1_t, er1, e)
        n_A_tow += len(res["A_tow"])
        n_A_awy += len(res["A_awy"])
        n_Ap_tow += len(res["Apure_tow"])
        n_Ap_awy += len(res["Apure_awy"])
    print(f"UT1 (pure drift + i.i.d. noise, 20 eps): naive A tow={n_A_tow} vs awy={n_A_awy} (drift-skewed!); "
          f"A-pure tow={n_Ap_tow} vs awy={n_Ap_awy} (expected ~symmetric)")
    assert n_A_tow > 3 * max(n_A_awy, 1), f"UT1 expected naive A to show drift skew, got {n_A_tow} vs {n_A_awy}"
    z_bin = abs(n_Ap_tow - n_Ap_awy) / math.sqrt(max(n_Ap_tow + n_Ap_awy, 1))
    assert z_bin < 3.0, f"UT1 expected A-pure symmetric (|z|<3), got {n_Ap_tow} vs {n_Ap_awy} (z={z_bin:.2f})"

    # UT2: Planted behind-habit local innovation on a realistic low-dim state manifold
    # cA on t=0..99 (queried region), cM on t=100..199 (continuation of R_100), cB on t=200..999
    cA = rng.normal(0, 1.0, size=(17,)).astype(np.float32); cA[1] = 0.0
    cM = rng.normal(0, 1.0, size=(17,)).astype(np.float32); cM[1] = 0.0
    cB = rng.normal(0, 1.0, size=(17,)).astype(np.float32); cB[1] = 0.0
    S2 = rng.normal(0, 0.05, size=(E, 1000, 17)).astype(np.float32)
    S2[:, :100, :] += cA[None, None, :]
    S2[:, 100:200, :] += cM[None, None, :]
    S2[:, 200:, :] += cB[None, None, :]
    S2[:, :, 1] = 0.0
    A2 = rng.normal(0, 0.10, size=(E, 1000, 6)).astype(np.float32)
    A2[10:, :100, :] += 0.30  # rms shift = 0.30 at region A from ep 10 onward
    R2 = rng.normal(1.0, 0.5, size=(E, 1000)).astype(np.float32)
    R2[10, :200] -= 0.10      # every t in 0..99 has R_100 inside 0..199 -> d100 = -10.0 (z100 = -2.00)
    R2[20:, :200] += 0.50     # every t in 0..99 has g100_loc = +50.0 in post2=[22..31]
    R100_2 = compute_r100(R2)
    er2 = R2.sum(axis=1)
    res2 = analyze_episode_small_cases(
        torch.from_numpy(S2[:, :T_MAX]).to(DEV),
        torch.from_numpy(A2[:, :T_MAX]).to(DEV),
        torch.from_numpy(R2[:, :T_MAX]).to(DEV),
        torch.from_numpy(R100_2).to(DEV),
        torch.cos(torch.from_numpy(S2[:, :T_MAX, 1]).to(DEV)) >= 0.0,
        er2, 10,
    )
    b_cases = [c for c in res2["B_tow"] if c["t"] < 100]
    assert len(b_cases) >= 1, f"UT2 failed to detect planted Type B case: {res2['B_tow']}"
    c0 = b_cases[0]
    print(f"UT2 (planted Type B): n={len(b_cases)}, u_rms={c0['u_rms']:.3f} (tgt 0.30), "
          f"z1_S1={c0['z1_S1']:.2f} (tgt -0.20), z100_S1={c0['z100_S1']:.2f} (tgt -2.00), "
          f"g100_loc={c0['g100_loc']:+.1f} (tgt +50.0)")
    assert abs(c0["u_rms"] - 0.30) < 0.06
    assert abs(c0["z100_S1"] - (-2.0)) < 0.35
    assert abs(c0["g100_loc"] - 50.0) < 5.0
    print("UNIT TESTS PASSED!\n")


def summarize_array(vals: list[float]) -> str:
    if not vals:
        return "n=0"
    a = np.array(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return "n=0"
    q05, q10, q25, q50, q75, q90 = np.percentile(a, [5, 10, 25, 50, 75, 90])
    return (f"n={len(a):5d} | min={a.min():+6.2f} p05={q05:+6.2f} p10={q10:+6.2f} "
            f"p25={q25:+6.2f} med={q50:+6.2f} p75={q75:+6.2f} p90={q90:+6.2f} max={a.max():+6.2f}")


def main():
    t0 = time.time()
    configure_runtime()
    run_unit_tests()

    paths = sorted(p for p in glob.glob(f"{LEAD}/*/life_rows.pt") if "handover" not in p)
    lives = []
    for p in paths:
        dname = os.path.basename(os.path.dirname(p))
        if any(tok in dname for tok in ("neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")):
            continue
        L = torch.load(p, map_location="cpu", weights_only=False)
        S = L["S"].numpy()
        n_eps = len(S) // 1000
        if n_eps < 80:
            continue
        A = L["A"].numpy()
        R = L["R"].numpy()
        er = np.array(L["ep_returns"], dtype=np.float64)
        lives.append((short_life_name(dname), config_group(short_life_name(dname)), S, A, R, er))

    print(f"Loaded {len(lives)} untouched v5 whole lives ({len(set(x[1] for x in lives))} settings) in {time.time()-t0:.1f}s")

    all_cases = defaultdict(list)
    per_life_counts = []
    escape_rows = []
    try_rows = []
    birth_risers = []

    for name, grp, S_raw, A_raw, R_raw, er in lives:
        n_eps = len(S_raw) // 1000
        S_ep = S_raw[: n_eps * 1000].reshape(n_eps, 1000, 17)
        A_ep = A_raw[: n_eps * 1000].reshape(n_eps, 1000, 6)
        R_ep = R_raw[: n_eps * 1000].reshape(n_eps, 1000)
        R100 = compute_r100(R_ep)
        end_cls = classify_life_end(S_raw, er)
        ep_info = [classify_episode(S_ep[e]) for e in range(n_eps)]
        ep_cls = [x["cls"] for x in ep_info]

        S_t = torch.from_numpy(S_ep[:, :T_MAX]).to(DEV)
        A_t = torch.from_numpy(A_ep[:, :T_MAX]).to(DEV)
        R1_t = torch.from_numpy(R_ep[:, :T_MAX]).to(DEV)
        R100_t = torch.from_numpy(R100).to(DEV)
        UP_t = torch.cos(S_t[:, :, 1]) >= 0.0

        # 1. Small within-way cases across settled episodes e in 10..74
        l_cnt = defaultdict(int)
        for e in range(10, min(75, n_eps - 22)):
            # Require whole span [e-5..e+21] stays in same coarse way (no way switch)
            span_cls = set(ep_cls[e - 5 : e + 22])
            if len(span_cls) != 1:
                continue
            way = next(iter(span_cls))
            if way not in ("on_back", "level_run", "tilted_run"):
                continue
            res = analyze_episode_small_cases(S_t, A_t, R1_t, R100_t, UP_t, er, e)
            l_cnt["eps_scanned"] += 1
            l_cnt["dep_A"] += res["n_dep_A"]
            l_cnt["pure_dep"] += res["n_pure_dep"]
            for key in ("A_tow", "A_awy", "Apure_tow", "Apure_awy", "Adrift_tow", "B_tow", "B_awy"):
                for item in res[key]:
                    item["life"] = name
                    item["grp"] = grp
                    item["way"] = way
                    item["end_cls"] = end_cls
                    all_cases[key].append(item)
                l_cnt[key] += len(res[key])
        per_life_counts.append((name, grp, end_cls, dict(l_cnt)))

        # 2. Escape episodes for lives that got up (level, and separately nose_tilted)
        if end_cls in ("level", "nose_tilted"):
            e_up = next((e for e in range(n_eps) if ep_cls[e] in ("level_run", "tilted_run")), None)
            # Earliest clumsy upright attempt before e_up
            e_try = None
            if e_up is not None and e_up >= 2:
                for e in range(1, e_up):
                    if (ep_info[e]["max_up_run"] >= 50 and ep_info[e]["max_up_run_vx"] >= 0.5) or ep_info[e]["up_frac"] >= 0.30:
                        e_try = e
                        break
            if e_up == 0:
                birth_risers.append((name, grp, end_cls, float(er[0]), float(er[12:22].mean())))
            elif e_up is not None:
                row = analyze_escape_episode(S_t, A_t, R1_t, R100_t, UP_t, er, e_up)
                row["life"] = name
                row["grp"] = grp
                row["end_cls"] = end_cls
                row["bucket"] = "settled(e>=5)" if e_up >= 5 else "early(1<=e<=4)"
                row["pre_max_ep_ret"] = float(er[:e_up].max())
                escape_rows.append(row)
                if e_try is not None:
                    trow = analyze_escape_episode(S_t, A_t, R1_t, R100_t, UP_t, er, e_try)
                    trow["life"] = name
                    trow["grp"] = grp
                    trow["end_cls"] = end_cls
                    trow["e_up"] = e_up
                    trow["bucket"] = "settled(e>=5)" if e_try >= 5 else "early(1<=e<=4)"
                    try_rows.append(trow)

    print(f"\nFinished scanning all {len(lives)} lives in {time.time()-t0:.1f}s\n")

    print("================ 1. SMALL-CASE COUNTS & ANTI-DRIFT CONTROL ================")
    for key in ("A_tow", "A_awy", "Apure_tow", "Apure_awy", "Adrift_tow", "B_tow", "B_awy"):
        items = all_cases[key]
        by_way = {w: sum(1 for x in items if x["way"] == w) for w in ("level_run", "on_back", "tilted_run")}
        n_lives = len(set(x["life"] for x in items))
        n_grps = len(set(x["grp"] for x in items))
        print(f"  {key:12s}: total={len(items):5d} (lives={n_lives:2d}, grps={n_grps:2d}) | by_way={by_way}")
    ratio_A = len(all_cases["A_tow"]) / max(len(all_cases["A_awy"]), 1)
    ratio_Ap = len(all_cases["Apure_tow"]) / max(len(all_cases["Apure_awy"]), 1)
    ratio_B = len(all_cases["B_tow"]) / max(len(all_cases["B_awy"]), 1)
    drift_share = len(all_cases["Adrift_tow"]) / max(len(all_cases["A_tow"]), 1)
    print(f"  Ratios: A tow/awy={ratio_A:.2f} | A-pure tow/awy={ratio_Ap:.2f} | A-drift share={drift_share:.3f} | B tow/awy={ratio_B:.2f}")

    print("\n================ 2. SMALL-CASE DEFICITS BEFOREHAND (ALL SCALES) & LATER GAIN ================")
    for key in ("A_tow", "Apure_tow", "Adrift_tow", "B_tow"):
        items = all_cases[key]
        print(f"\n--- {key} (n={len(items)}) ---")
        if not items:
            continue
        for field in ("z1_S1", "z100_S1", "z1_S1B", "z100_S1B", "z1_S2", "z100_S2", "z1_S3", "z100_S3", "g100_loc", "g100_excess", "g_ep"):
            if field not in items[0]:
                continue
            print(f"  {field:12s}: {summarize_array([x[field] for x in items])}")
        # Share behind thresholds
        z100 = np.array([x["z100_S1"] for x in items])
        z1 = np.array([x["z1_S1"] for x in items])
        print(f"  Behind shares (S1): z1<0: {(z1<0).mean():.3f}, z1<-1: {(z1<-1).mean():.3f} | "
              f"z100<0: {(z100<0).mean():.3f}, z100<-0.5: {(z100<-0.5).mean():.3f}, "
              f"z100<-1.0: {(z100<-1.0).mean():.3f}, z100<-1.5: {(z100<-1.5).mean():.3f}, z100<-2.0: {(z100<-2.0).mean():.3f}")
        if "z100_S1B" in items[0]:
            z100b = np.array([x["z100_S1B"] for x in items])
            print(f"  Behind shares (S1_B): z100B<0: {(z100b<0).mean():.3f}, <-0.5: {(z100b<-0.5).mean():.3f}, "
                  f"<-1.0: {(z100b<-1.0).mean():.3f}, <-1.5: {(z100b<-1.5).mean():.3f}, <-2.0: {(z100b<-2.0).mean():.3f}")
        # Split by way (level_run vs on_back)
        for way in ("level_run", "on_back"):
            sub = [x for x in items if x["way"] == way]
            if not sub:
                continue
            print(f"  [{way:9s}] z100_S1: {summarize_array([x['z100_S1'] for x in sub])}")
            print(f"  [{way:9s}] g100_ex: {summarize_array([x['g100_excess'] for x in sub])}")
        # Subset that ACTUALLY looked behind beforehand (z100_S1 < -0.5 and < -1.0)
        for thr in (-0.5, -1.0, -1.5):
            sub = [x for x in items if x["z100_S1"] < thr]
            if not sub:
                print(f"  [z100_S1 < {thr:+.1f}]: n=0")
                continue
            print(f"  [z100_S1 < {thr:+.1f}]: n={len(sub):4d} | med z1={np.median([x['z1_S1'] for x in sub]):+.2f} "
                  f"z100={np.median([x['z100_S1'] for x in sub]):+.2f} | "
                  f"med g100_loc={np.median([x['g100_loc'] for x in sub]):+.1f} "
                  f"g100_ex={np.median([x['g100_excess'] for x in sub]):+.1f} "
                  f"(mean ex={np.mean([x['g100_excess'] for x in sub]):+.1f}) "
                  f"g_ep={np.median([x['g_ep'] for x in sub]):+.0f}")

    # Compare A-pure toward vs away on z1, z100 (selection/causality check!)
    print("\n--- CAUSALITY CHECK: A-pure TOWARD vs AWAY (if single turns pull habit, toward should have HIGHER z100!) ---")
    for label, key in [("A-pure TOWARD", "Apure_tow"), ("A-pure AWAY  ", "Apure_awy"),
                       ("B TOWARD     ", "B_tow"), ("B AWAY       ", "B_awy")]:
        items = all_cases[key]
        if not items:
            print(f"  {label}: n=0")
            continue
        print(f"  {label} (n={len(items):4d}): mean z1={np.mean([x['z1_S1'] for x in items]):+.3f}, "
              f"mean z100={np.mean([x['z100_S1'] for x in items]):+.3f}, "
              f"med z100={np.median([x['z100_S1'] for x in items]):+.3f}, "
              f"mean g100_ex={np.mean([x['g100_excess'] for x in items]):+.2f}")

    print("\n================ 3. FIRST UPRIGHT EPISODES OF LIVES THAT GOT UP ================")
    print(f"Birth risers (e_up == 0, NO prior habit in life): n={len(birth_risers)}")
    for b in birth_risers:
        print(f"  {b[0]:24s} ({b[2]:11s}) | ep0_ret={b[3]:+7.1f} | post2_ret={b[4]:+7.1f}")

    print(f"\nFirst upright running episodes (e_up >= 1): n={len(escape_rows)}")
    hdr = (f"{'life':22s} {'end':7s} {'e':>2s} {'nP':>2s} {'preR':>6s} {'epR':>6s} {'p2R':>6s} | "
           f"{'opCov':>5s} {'opD':>4s} {'z1_op':>6s} {'z100op':>6s} {'z100m':>6s} {'z100B':>6s} {'z100S2':>6s} | "
           f"{'allCv':>5s} {'z1S3':>5s} {'z100S3':>6s} {'p10S3':>6s} {'S4_ep':>6s} | {'g100op':>6s} {'g_ep':>6s}")
    print(hdr)
    for r in sorted(escape_rows, key=lambda x: (x["end_cls"], x["e"], x["life"])):
        print(
            f"{r['life'][:22]:22s} {r['end_cls'][:7]:7s} {r['e']:2d} {r['n_pre']:2d} "
            f"{r['pre_ret']:6.0f} {r['ep_ret']:6.0f} {r['post2_ret']:6.0f} | "
            f"{r['op_cov']:5.2f} {r['op_d_med']:4.2f} {r['op_z1_S1_mean']:+6.2f} {r['op_z100_S1_mean']:+6.2f} "
            f"{r['op_z100_S1_min']:+6.2f} {r['op_z100_S1B']:+6.2f} {r['op_z100_S2_mean']:+6.2f} | "
            f"{r['all_cov']:5.2f} {r['all_z1_S3_mean']:+5.2f} {r['all_z100_S3_mean']:+6.2f} "
            f"{r['all_z100_S3_p10']:+6.2f} {r['ep_z_S4']:+6.2f} | {r['op_g100_loc']:+6.0f} {r['g_ep']:+6.0f}"
        )

    print(f"\nEarliest clumsy upright-attempt episodes BEFORE e_up (e_try >= 1): n={len(try_rows)}")
    print(hdr)
    for r in sorted(try_rows, key=lambda x: (x["end_cls"], x["e"], x["life"])):
        print(
            f"{r['life'][:22]:22s} {r['end_cls'][:7]:7s} {r['e']:2d} {r['n_pre']:2d} "
            f"{r['pre_ret']:6.0f} {r['ep_ret']:6.0f} {r['post2_ret']:6.0f} | "
            f"{r['op_cov']:5.2f} {r['op_d_med']:4.2f} {r['op_z1_S1_mean']:+6.2f} {r['op_z100_S1_mean']:+6.2f} "
            f"{r['op_z100_S1_min']:+6.2f} {r['op_z100_S1B']:+6.2f} {r['op_z100_S2_mean']:+6.2f} | "
            f"{r['all_cov']:5.2f} {r['all_z1_S3_mean']:+5.2f} {r['all_z100_S3_mean']:+6.2f} "
            f"{r['all_z100_S3_p10']:+6.2f} {r['ep_z_S4']:+6.2f} | {r['op_g100_loc']:+6.0f} {r['g_ep']:+6.0f}"
        )

    print("\n================ 4. HEAD-TO-HEAD SCALE PLACEMENT (ESCAPES vs SMALL CASES) ================")
    for esc_name, rows in [
        ("level e_up settled (e>=5)", [r for r in escape_rows if r["end_cls"] == "level" and r["e"] >= 5]),
        ("level e_up early (1<=e<=4)", [r for r in escape_rows if r["end_cls"] == "level" and r["e"] < 5]),
        ("level e_up ALL (e>=1)", [r for r in escape_rows if r["end_cls"] == "level"]),
        ("tilted e_up ALL (e>=1)", [r for r in escape_rows if r["end_cls"] == "nose_tilted"]),
        ("level e_try (before e_up)", [r for r in try_rows if r["end_cls"] == "level"]),
    ]:
        print(f"\n  [{esc_name}] n={len(rows)}")
        if not rows:
            continue
        for label, field, ref_key, ref_field in [
            ("op_z1_S1   vs B_tow z1_S1   ", "op_z1_S1_mean", "B_tow", "z1_S1"),
            ("op_z100_S1 vs B_tow z100_S1 ", "op_z100_S1_mean", "B_tow", "z100_S1"),
            ("op_z100_S1B vs B_tow z100S1B", "op_z100_S1B", "B_tow", "z100_S1B"),
            ("all_z100_S3 vs B_tow z100_S3", "all_z100_S3_mean", "B_tow", "z100_S3"),
            ("op_z100_min vs A_tow z100_S1", "op_z100_S1_min", "A_tow", "z100_S1"),
        ]:
            ev = np.array([r[field] for r in rows], dtype=np.float64)
            rv = np.array([x[ref_field] for x in all_cases[ref_key]], dtype=np.float64)
            pcts = [float((rv <= v).mean() * 100.0) for v in ev]
            print(f"    {label}: esc={np.round(ev, 2).tolist()} | pct_in_small={np.round(pcts, 1).tolist()}% "
                  f"| small[p05,p50,p95]=[{np.percentile(rv,5):+.2f},{np.percentile(rv,50):+.2f},{np.percentile(rv,95):+.2f}]")

    print("\n================ 5. TOP 15 MOST BEHIND-HABIT SMALL TYPE-B CASES (BY z100_S1) ================")
    b_sorted = sorted(all_cases["B_tow"], key=lambda x: x["z100_S1"])[:15]
    for x in b_sorted:
        print(f"  {x['life'][:20]:20s} {x['way'][:5]:5s} ep={x['e']:2d} t={x['t']:3d} | "
              f"u={x['u_rms']:.2f} cos2={x['cos2']:.2f} | z1={x['z1_S1']:+5.2f} z100={x['z100_S1']:+5.2f} "
              f"z100B={x['z100_S1B']:+5.2f} z100S3={x['z100_S3']:+5.2f} | g100={x['g100_loc']:+6.1f} ex={x['g100_excess']:+6.1f} gep={x['g_ep']:+6.0f}")

    print(f"\nDONE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
