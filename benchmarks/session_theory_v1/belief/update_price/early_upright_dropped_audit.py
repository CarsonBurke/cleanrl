"""Early upright starts audit: did stuck lives already hold the start of a way up, and drop it?
(Lead 2ebe8782; saved lives only, meanings and blind guesses pre-registered in reply b51f5743).

Corpus: all 33 untouched non-handover 100-ep v5 lives (12 settings, seed=1, act_std=0.1).
  - risen (level): 20 lives
  - back (on_back): 8 lives
  - nose_tilted: 4 lives (reported separately)
  - broken_back: 1 life (reported separately)

Mandatory synthetic unit tests run BEFORE any real data is loaded:
  UT1: contiguous strictly-upright best_vx20 / best_vx50 never cross back turns or count <w segments.
  UT2: exact turn-by-turn cumulative upright-turn matching T_r(U_b) closes 100% of synthetic gap
       when back and risen follow identical per-upright-turn learning curves.
  UT3: noise-debiased RMS policy movement recovers 0 on stationary noisy acts and true delta on shifted acts.
  UT4 (on real checkpoints): actor checkpoint A[step] - m_ckpt(S[step]) matches act_std=0.1 Gaussian noise
       and m_birth(S[0]) matches A[0] within act_std=0.1 (verifies exact normalization & architecture).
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
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end


def best_contiguous_upright_mean(vals: np.ndarray, up: np.ndarray, w: int) -> float:
    """Max mean of vals[t : t+w] over all windows where up[t : t+w] is ALL True. NaN if none."""
    n = len(vals)
    if n < w:
        return float("nan")
    up_i = up.astype(np.int32)
    cs_up = np.concatenate([[0], np.cumsum(up_i)])
    win_up = cs_up[w:] - cs_up[:-w]
    valid = win_up == w
    if not np.any(valid):
        return float("nan")
    cs_v = np.concatenate([[0.0], np.cumsum(vals.astype(np.float64))])
    win_m = (cs_v[w:] - cs_v[:-w]) / w
    return float(np.max(win_m[valid]))


def best_contiguous_upright_mean_across_eps(vals_ep: np.ndarray, up_ep: np.ndarray, w: int) -> float:
    """Max strictly-upright w-turn mean inside any single episode (never crosses episode resets)."""
    best = float("nan")
    for e in range(len(vals_ep)):
        v = best_contiguous_upright_mean(vals_ep[e], up_ep[e], w)
        if np.isfinite(v) and (not np.isfinite(best) or v > best):
            best = v
    return best


def best_contiguous_upright_prefix(vals_flat: np.ndarray, up_flat: np.ndarray, T_end: int, w: int, ep_len: int = 1000) -> float:
    """Max strictly-upright w-turn mean in turns [0, T_end) without ever crossing episode boundaries."""
    best = float("nan")
    t = 0
    while t < T_end:
        t_hi = min(T_end, ((t // ep_len) + 1) * ep_len)
        v = best_contiguous_upright_mean(vals_flat[t:t_hi], up_flat[t:t_hi], w)
        if np.isfinite(v) and (not np.isfinite(best) or v > best):
            best = v
        t = t_hi
    return best


def opening_upright_len(up_ep_1d: np.ndarray) -> int:
    """Consecutive True values starting from turn 0."""
    bad = np.flatnonzero(~up_ep_1d)
    return int(bad[0]) if len(bad) > 0 else len(up_ep_1d)


def turn_at_cum_upright(up_flat: np.ndarray, target_u: int) -> int:
    """Return smallest T_end such that up_flat[:T_end].sum() == target_u (or len if never reached)."""
    if target_u <= 0:
        return 0
    idx = np.flatnonzero(up_flat)
    if len(idx) < target_u:
        return len(up_flat)
    return int(idx[target_u - 1] + 1)


def debiased_rms_move_knn(
    S_prev: np.ndarray,
    A_prev: np.ndarray,
    S_curr: np.ndarray,
    A_curr: np.ndarray,
    scale: np.ndarray,
    k: int = 8,
    radius: float = 0.75,
    act_std: float = 0.1,
) -> tuple[float, float, int]:
    """Noise-debiased RMS policy change between upright turns of ep e-1 and ep e via k-NN."""
    if len(S_prev) < k or len(S_curr) == 0:
        return float("nan"), 0.0, 0
    sp = torch.from_numpy((S_prev / scale).astype(np.float32)).to(DEV)
    sc = torch.from_numpy((S_curr / scale).astype(np.float32)).to(DEV)
    ap = torch.from_numpy(A_prev.astype(np.float32)).to(DEV)
    ac = torch.from_numpy(A_curr.astype(np.float32)).to(DEV)
    d2 = torch.cdist(sc, sp, p=2.0).pow(2) / S_prev.shape[1]
    vals, idx = torch.topk(d2, k=k, dim=1, largest=False)
    d_med = vals.sqrt().median(dim=1).values
    keep = d_med <= radius
    n_keep = int(keep.sum().item())
    frac = float(keep.float().mean().item())
    if n_keep < 5:
        return float("nan"), frac, n_keep
    bar_a = ap[idx[keep]].mean(dim=1)  # (n_keep, 6)
    msq = float((ac[keep] - bar_a).pow(2).mean().item())
    noise_var = (act_std ** 2) * (1.0 + 1.0 / k)
    deb = math.sqrt(max(0.0, msq - noise_var))
    return deb, frac, n_keep


def auroc_greater(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUROC for P(pos > neg) + 0.5 P(pos == neg), ignoring NaNs."""
    p = pos[np.isfinite(pos)]
    q = neg[np.isfinite(neg)]
    if len(p) == 0 or len(q) == 0:
        return float("nan")
    diff = p[:, None] - q[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(p) * len(q)))


def pct_rank(val: float, ref: np.ndarray) -> float:
    """Percentile rank of val inside ref (0..100), midpoint for ties."""
    r = ref[np.isfinite(ref)]
    if not np.isfinite(val) or len(r) == 0:
        return float("nan")
    return float(100.0 * (np.sum(r < val) + 0.5 * np.sum(r == val)) / len(r))


def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================", flush=True)
    # UT1: strictly upright contiguous windows never cross back turns or count <w segments
    up = np.zeros(120, dtype=bool)
    vx = np.zeros(120, dtype=np.float32)
    up[0:25] = True; vx[0:25] = 1.0
    up[25] = False; vx[25] = 100.0  # back spike!
    up[26:80] = True; vx[26:80] = 2.0  # length 54
    up[80] = False; vx[80] = 50.0
    up[81:100] = True; vx[81:100] = 9.0  # length 19 (< 20)
    b20 = best_contiguous_upright_mean(vx, up, 20)
    b50 = best_contiguous_upright_mean(vx, up, 50)
    lo = opening_upright_len(up)
    assert abs(b20 - 2.0) < 1e-6, f"UT1 b20={b20}"
    assert abs(b50 - 2.0) < 1e-6, f"UT1 b50={b50}"
    assert lo == 25, f"UT1 lo={lo}"
    # Also ensure episode boundary is never crossed
    vx2 = np.ones((2, 100), dtype=np.float32)
    vx2[0, 90:100] = 10.0; vx2[1, 0:10] = 10.0
    up2 = np.ones((2, 100), dtype=bool)
    bp = best_contiguous_upright_prefix(vx2.reshape(-1), up2.reshape(-1), 200, 20, ep_len=100)
    assert abs(bp - 5.5) < 1e-6, f"UT1 ep boundary crossed: {bp}"
    print(f"UT1 PASS: b20={b20:.3f}, b50={b50:.3f}, L_open={lo}, ep-boundary-safe={bp:.3f}", flush=True)

    # UT2: exact cumulative upright-turn matching T_r(U_b)
    # Back: U_ep = [200, 150, 50, 20, 20, 20, 20], Risen: U_ep = [900, 1000, 1000, ...]
    # Identical learning curve vx(u) = 0.002 * u on upright turns!
    def make_syn(u_list):
        E = len(u_list)
        up_arr = np.zeros((E, 1000), dtype=bool)
        vx_arr = np.zeros((E, 1000), dtype=np.float32)
        u_cnt = 0
        for e, u in enumerate(u_list):
            up_arr[e, :u] = True
            vx_arr[e, :u] = 0.002 * np.arange(u_cnt, u_cnt + u, dtype=np.float32)
            u_cnt += u
        return up_arr.reshape(-1), vx_arr.reshape(-1)

    up_b, vx_b = make_syn([200, 150, 50, 20, 20, 20, 20])
    up_r, vx_r = make_syn([900, 1000, 1000, 1000, 1000, 1000, 1000])
    T_b = 2000  # end of ep 1 (e_pre_U = 1, U_b = 350)
    U_b = int(up_b[:T_b].sum())
    assert U_b == 350
    T_r = turn_at_cum_upright(up_r, U_b)
    assert T_r == 350 and int(up_r[:T_r].sum()) == U_b
    b_val = best_contiguous_upright_prefix(vx_b, up_b, T_b, 20)
    r_ep = best_contiguous_upright_prefix(vx_r, up_r, T_b, 20)
    r_u = best_contiguous_upright_prefix(vx_r, up_r, T_r, 20)
    assert abs(b_val - r_u) < 1e-5, f"UT2 mismatch: b={b_val} vs r_u={r_u}"
    assert r_ep - b_val > 3.0, f"UT2 matched-ep gap too small: {r_ep - b_val}"
    print(f"UT2 PASS: U_b={U_b} | back={b_val:.4f} vs risen(same ep)={r_ep:.4f} vs risen(same U_cum, T_r={T_r})={r_u:.4f}", flush=True)

    # UT3: noise-debiased RMS policy movement
    rng = np.random.default_rng(0)
    S0 = rng.normal(size=(400, 17)).astype(np.float32)
    S1 = S0 + rng.normal(scale=0.05, size=(400, 17)).astype(np.float32)
    scale = np.ones(17, dtype=np.float32)
    A0 = rng.normal(scale=0.1, size=(400, 6)).astype(np.float32)
    A1_null = rng.normal(scale=0.1, size=(400, 6)).astype(np.float32)
    A1_shift = 0.25 + rng.normal(scale=0.1, size=(400, 6)).astype(np.float32)
    d_null, f_null, _ = debiased_rms_move_knn(S0, A0, S1, A1_null, scale, k=8, radius=0.75)
    d_shift, f_shift, _ = debiased_rms_move_knn(S0, A0, S1, A1_shift, scale, k=8, radius=0.75)
    assert d_null < 0.04, f"UT3 null failed: {d_null}"
    assert abs(d_shift - 0.25) < 0.03, f"UT3 shift failed: {d_shift}"
    print(f"UT3 PASS: null_deb={d_null:.4f} (frac={f_null:.2f}), shift0.25_deb={d_shift:.4f} (frac={f_shift:.2f})", flush=True)
    print("UNIT TESTS PASSED!\n", flush=True)


def load_ckpt_nets(ckpt_path: str):
    """Load exact ActorNet, WorthNet, obs_mean, obs_std, rho, gamma from checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck["args"]
    # Infer widths from weights directly in case args differs or is missing
    aw = ck["actor"]["net.0.weight"].shape[0]
    qw = ck["worth"]["net.0.weight"].shape[0]
    obs_dim = ck["obs_mean"].shape[0]
    act_dim = ck["actor"]["net.6.weight"].shape[0] if "net.6.weight" in ck["actor"] else 6
    actor = ActorNet(obs_dim, act_dim, aw).to(DEV)
    worth = WorthNet(obs_dim, act_dim, qw).to(DEV)
    actor.load_state_dict(ck["actor"], strict=True)
    worth.load_state_dict(ck["worth"], strict=True)
    actor.eval(); worth.eval()
    obs_mean = ck["obs_mean"].to(DEV, dtype=torch.float32)
    obs_std = ck["obs_std"].to(DEV, dtype=torch.float32)
    rho = float(ck["rho"])
    gamma = float(args.get("gamma", 1.0))
    step = int(ck["step"])
    return actor, worth, obs_mean, obs_std, rho, gamma, step, aw, qw


@torch.no_grad()
def eval_actor_worth(actor, worth, obs_mean, obs_std, S_np: np.ndarray, A_lived_np: np.ndarray | None, eps_bank: torch.Tensor):
    """Return m(S), q(S, m), q_stoch(S) over fixed antithetic eps_bank (K, 6), and q(S, A_lived)."""
    if len(S_np) == 0:
        return None
    s = torch.from_numpy(S_np.astype(np.float32)).to(DEV)
    sn = ((s - obs_mean[None, :]) / obs_std[None, :]).clamp(-10.0, 10.0)
    m = actor.net(sn).clamp(-1.0, 1.0)
    q_det = worth.net(torch.cat([sn, m], dim=-1))[..., 0]
    # Antithetic stochastic mean E_e[q(s, clip(m + 0.1*e, -1, 1))]
    K = eps_bank.shape[0]
    a_st = (m[:, None, :] + 0.1 * eps_bank[None, :, :]).clamp(-1.0, 1.0)
    sn_st = sn[:, None, :].expand(-1, K, -1)
    q_st = worth.net(torch.cat([sn_st, a_st], dim=-1).reshape(-1, sn.shape[-1] + m.shape[-1]))[..., 0].reshape(-1, K).mean(dim=1)
    q_liv = None
    if A_lived_np is not None:
        al = torch.from_numpy(A_lived_np.astype(np.float32)).to(DEV)
        q_liv = worth.net(torch.cat([sn, al], dim=-1))[..., 0]
    return m.cpu().numpy(), q_det.cpu().numpy(), q_st.cpu().numpy(), (q_liv.cpu().numpy() if q_liv is not None else None)


def find_settling_eps(U_ep: np.ndarray, bk_frac: np.ndarray, er: np.ndarray):
    """
    Primary (e_set_U): first e >= 1 such that U_ep[e:e+5] are all < 100 -> e_pre_U = e_set_U - 1.
    Sensitivity (e_set_R): first e >= 1 with bk_frac[e] >= 0.50 and er[e] >= 400 -> e_pre_R = e_set_R - 1.
    """
    E = len(U_ep)
    e_set_U = None
    for e in range(1, E - 4):
        if np.all(U_ep[e : e + 5] < 100):
            e_set_U = e
            break
    if e_set_U is None:
        e_set_U = E - 1
    e_set_R = None
    for e in range(1, E):
        if bk_frac[e] >= 0.50 and er[e] >= 400.0:
            e_set_R = e
            break
    if e_set_R is None:
        e_set_R = E - 1
    return e_set_U, e_set_U - 1, e_set_R, e_set_R - 1


def prefix_upright_metrics(vx_flat: np.ndarray, r_flat: np.ndarray, up_flat: np.ndarray, T_end: int) -> dict:
    """Compute all upright metrics on turns [0, T_end)."""
    up_sub = up_flat[:T_end]
    vx_sub = vx_flat[:T_end]
    r_sub = r_flat[:T_end]
    u_idx = np.flatnonzero(up_sub)
    n_u = len(u_idx)
    if n_u == 0:
        return dict(n_u=0, b20=float("nan"), b50=float("nan"), mvx=float("nan"), mr=float("nan"),
                    mvx100=float("nan"), mr100=float("nan"), f_gt1=float("nan"))
    last_idx = u_idx[-min(100, n_u):]
    return dict(
        n_u=n_u,
        b20=best_contiguous_upright_prefix(vx_flat, up_flat, T_end, 20),
        b50=best_contiguous_upright_prefix(vx_flat, up_flat, T_end, 50),
        mvx=float(vx_sub[u_idx].mean()),
        mr=float(r_sub[u_idx].mean()),
        mvx100=float(vx_sub[last_idx].mean()),
        mr100=float(r_sub[last_idx].mean()),
        f_gt1=float((vx_sub[u_idx] > 1.0).mean()),
    )


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    run_unit_tests()

    # Load all 33 untouched non-handover 100-ep v5 lives (exact same filter as within_life_memory_forecast.py)
    paths = sorted(p for p in glob.glob(os.path.join(LEAD, "*", "life_rows.pt")) if "handover" not in p)
    lives = []
    for p in paths:
        d = os.path.dirname(p)
        bname = os.path.basename(d)
        if any(tok in bname for tok in ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")):
            continue
        row = torch.load(p, map_location="cpu", weights_only=False)
        S = row["S"].numpy()
        if len(S) < 80000:
            continue
        A = row["A"].numpy()
        R = row["R"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[: E * 1000].reshape(E, 1000, -1)
        A_ep = A[: E * 1000].reshape(E, 1000, -1)
        R_ep = R[: E * 1000].reshape(E, 1000)
        cos_p = np.cos(S_ep[:, :, 1])
        up90 = cos_p >= 0.0
        up60 = cos_p >= 0.5
        vx_ep = S_ep[:, :, 8]
        name = short_life_name(bname)
        cls = classify_life_end(S, er)
        lives.append(dict(
            dir=d,
            name=name,
            cfg=config_group(name),
            cls=cls,
            gamma=float(row["args"].get("gamma", 1.0)),
            act_width=int(row["args"].get("act_width", 128)),
            q_width=int(row["args"].get("q_width", 256)),
            S_ep=S_ep, A_ep=A_ep, R_ep=R_ep, er=er,
            up90=up90, up60=up60, vx_ep=vx_ep,
            U_ep=up90.sum(axis=1),
            U60_ep=up60.sum(axis=1),
            bk_frac=(~up90).mean(axis=1),
            L_open=np.array([opening_upright_len(up90[e]) for e in range(E)], dtype=np.int32),
        ))

    by_cls = defaultdict(list)
    for lv in lives:
        by_cls[lv["cls"]].append(lv)
    print(f"Loaded {len(lives)} lives ({time.perf_counter()-t0:.1f}s): "
          + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_cls.items())), flush=True)
    assert len(lives) == 33, f"Expected 33 lives, got {len(lives)}"
    assert len(by_cls["on_back"]) == 8 and len(by_cls["level"]) == 20 and len(by_cls["nose_tilted"]) == 4

    # UT4: verify birth actor (seed=1) and ckpt_ep02 / ckpt_ep05 alignment against lived acts A[0], A[3000], A[6000]
    print("================ UT4: CHECKPOINT & BIRTH ACTOR VERIFICATION ================", flush=True)
    birth_actors = {}
    for aw in sorted({lv["act_width"] for lv in lives}):
        # In one_life_neural_v5_lives.py, WorthNet is created BEFORE ActorNet under torch.manual_seed(1)!
        # Check whether qw affects ActorNet seed draw! Group by (qw, aw).
        pass
    for qw, aw in sorted({(lv["q_width"], lv["act_width"]) for lv in lives}):
        torch.manual_seed(1)
        _ = WorthNet(17, 6, qw).to(DEV)
        ba = ActorNet(17, 6, aw).to(DEV)
        ba.eval()
        birth_actors[(qw, aw)] = ba

    rng0 = torch.Generator(device=DEV).manual_seed(101)
    e0_exact = (0.1 * torch.randn(6, device=DEV, generator=rng0)).cpu().numpy()
    max_birth_err = 0.0
    res_birth_list, res_ep02_list, res_ep05_list = [], [], []
    for lv in lives:
        ba = birth_actors[(lv["q_width"], lv["act_width"])]
        with torch.no_grad():
            s0 = torch.from_numpy(lv["S_ep"][0, 0:1].astype(np.float32)).to(DEV)
            m0 = ba.net(s0.clamp(-10.0, 10.0)).clamp(-1.0, 1.0).cpu().numpy()[0]
            res_birth_list.append(lv["A_ep"][0, 0] - m0)
            max_birth_err = max(max_birth_err, float(np.max(np.abs(lv["A_ep"][0, 0] - np.clip(m0 + e0_exact, -1.0, 1.0)))))
        for ep_ck, out_list in [(2, res_ep02_list), (5, res_ep05_list)]:
            p_ck = os.path.join(lv["dir"], f"ckpt_ep{ep_ck:02d}.pt")
            assert os.path.exists(p_ck), f"Missing {p_ck}"
            actor, worth, om, os_, rho, gam, step, aw, qw = load_ckpt_nets(p_ck)
            assert step == (ep_ck + 1) * 1000, f"Unexpected step {step} in {p_ck}"
            with torch.no_grad():
                st = torch.from_numpy(lv["S_ep"][ep_ck + 1, 0:1].astype(np.float32)).to(DEV)
                sn = ((st - om[None, :]) / os_[None, :]).clamp(-10.0, 10.0)
                mt = actor.net(sn).clamp(-1.0, 1.0).cpu().numpy()[0]
                out_list.append(lv["A_ep"][ep_ck + 1, 0] - mt)
    r_b = np.concatenate(res_birth_list); r_2 = np.concatenate(res_ep02_list); r_5 = np.concatenate(res_ep05_list)
    print(f"UT4 birth A[0]-clip(m_birth+e0)   : max_err={max_birth_err:.2e} (bit-exact across all 33 lives! raw rms={np.sqrt(np.mean(r_b**2)):.4f})", flush=True)
    print(f"UT4 ckpt_ep02 A[3000]-m_02(S[3000]): rms={np.sqrt(np.mean(r_2**2)):.4f} (expect ~0.100, n={len(r_2)} comps)", flush=True)
    print(f"UT4 ckpt_ep05 A[6000]-m_05(S[6000]): rms={np.sqrt(np.mean(r_5**2)):.4f} (expect ~0.100, n={len(r_5)} comps)", flush=True)
    assert max_birth_err < 1e-4, f"Birth actor mismatch: {max_birth_err}"
    assert np.sqrt(np.mean(r_2**2)) < 0.14 and np.sqrt(np.mean(r_5**2)) < 0.14, "Checkpoint mismatch!"

    # =================================================================================
    # SECTION 1: EPISODES 0-3, BACK vs RISEN (+ NOSE, BROKEN SEPARATELY)
    # =================================================================================
    print("\n================ SECTION 1: EPISODES 0-3 (BACK vs RISEN, NOSE SEPARATELY) ================", flush=True)
    groups = [("on_back", by_cls["on_back"]), ("level", by_cls["level"]), ("nose_tilted", by_cls["nose_tilted"]), ("broken_back", by_cls["broken_back"])]

    print("\n--- 1A. Per-episode upright turns, opening stretch, best 20/50t upright speed, mean upright speed & pay ---")
    for e in range(4):
        print(f"\n  [Episode {e}]")
        print(f"    {'group':12s} n  | {'U_ep med(mean)':15s} {'U60 med':8s} {'L_open med(mean)':17s} | "
              f"{'b20 med(mean) [n]':19s} {'b50 med(mean) [n]':19s} | {'b20_op med':10s} {'mvx_up':7s} {'mr_up':7s} {'mr_bk':7s} {'ret med':8s}")
        for gname, glv in groups:
            u_ep = np.array([lv["U_ep"][e] for lv in glv], dtype=float)
            u60 = np.array([lv["U60_ep"][e] for lv in glv], dtype=float)
            lo = np.array([lv["L_open"][e] for lv in glv], dtype=float)
            b20 = np.array([best_contiguous_upright_mean(lv["vx_ep"][e], lv["up90"][e], 20) for lv in glv])
            b50 = np.array([best_contiguous_upright_mean(lv["vx_ep"][e], lv["up90"][e], 50) for lv in glv])
            b20_op = np.array([best_contiguous_upright_mean(lv["vx_ep"][e, :lv["L_open"][e]], lv["up90"][e, :lv["L_open"][e]], 20) for lv in glv])
            mvx_u = np.array([lv["vx_ep"][e, lv["up90"][e]].mean() if lv["U_ep"][e] > 0 else np.nan for lv in glv])
            mr_u = np.array([lv["R_ep"][e, lv["up90"][e]].mean() if lv["U_ep"][e] > 0 else np.nan for lv in glv])
            mr_b = np.array([lv["R_ep"][e, ~lv["up90"][e]].mean() if lv["U_ep"][e] < 1000 else np.nan for lv in glv])
            ret = np.array([lv["er"][e] for lv in glv])
            def fmt_mm(arr):
                v = arr[np.isfinite(arr)]
                return f"{np.median(v):+.2f}({np.mean(v):+.2f})[{len(v):2d}]" if len(v) else "   nan      [ 0]"
            def fmt_m(arr):
                v = arr[np.isfinite(arr)]
                return f"{np.median(v):+6.2f}" if len(v) else "   nan"
            print(f"    {gname:12s} {len(glv):2d} | {np.median(u_ep):5.0f} ({np.mean(u_ep):5.0f})   {np.median(u60):5.0f}   "
                  f"{np.median(lo):5.0f} ({np.mean(lo):5.0f})     | "
                  f"{fmt_mm(b20):19s} {fmt_mm(b50):19s} | {fmt_m(b20_op):10s} {fmt_m(mvx_u):7s} {fmt_m(mr_u):7s} {fmt_m(mr_b):7s} {np.median(ret):+7.0f}")

    print("\n--- 1A-detail. Individual trajectories of all 8 BACK lives across episodes 0..5 ---")
    print(f"  {'life':20s} gam  | ep0..5 U_ep                    | ep0..5 L_open                  | ep0..3 best_vx20               | ep0..3 best_vx50               | ep0..5 ret")
    for lv in by_cls["on_back"]:
        us = " ".join(f"{lv['U_ep'][e]:4d}" for e in range(6))
        ls = " ".join(f"{lv['L_open'][e]:4d}" for e in range(6))
        b20s = " ".join(f"{best_contiguous_upright_mean(lv['vx_ep'][e], lv['up90'][e], 20):+5.2f}" for e in range(4))
        b50s = " ".join(f"{best_contiguous_upright_mean(lv['vx_ep'][e], lv['up90'][e], 50):+5.2f}" for e in range(4))
        rs = " ".join(f"{lv['er'][e]:+5.0f}" for e in range(6))
        print(f"  {lv['name']:20s} {lv['gamma']:.3f}| {us} | {ls} | {b20s} | {b50s} | {rs}")

    # 1B. Rule movement at upright places (0->1, 1->2, 2->3) + exact actor-net movement (birth->ep02->ep05)
    print("\n--- 1B. Rule movement at upright places: row k-NN (0->1, 1->2, 2->3), opening t=0..9, and exact actor nets ---")
    # Common state scale from ep 0..3 upright rows across all lives
    all_up_s = np.concatenate([lv["S_ep"][:4][lv["up90"][:4]] for lv in lives], axis=0)
    scale_up = np.maximum(all_up_s.std(axis=0), 1e-2)

    for e in [1, 2, 3]:
        print(f"\n  [Transition ep {e-1} -> ep {e}]")
        print(f"    {'group':12s} n  | {'kNN r<=0.75 deb (frac)':24s} | {'kNN r<=0.50 deb (frac)':24s} | {'open t=0..9 deb (raw)':22s}")
        for gname, glv in groups:
            d75, f75, d50, f50, dop, rop = [], [], [], [], [], []
            for lv in glv:
                sp = lv["S_ep"][e - 1][lv["up90"][e - 1]]
                ap = lv["A_ep"][e - 1][lv["up90"][e - 1]]
                sc = lv["S_ep"][e][lv["up90"][e]]
                ac = lv["A_ep"][e][lv["up90"][e]]
                v75, fr75, _ = debiased_rms_move_knn(sp, ap, sc, ac, scale_up, k=8, radius=0.75)
                v50, fr50, _ = debiased_rms_move_knn(sp, ap, sc, ac, scale_up, k=8, radius=0.50)
                d75.append(v75); f75.append(fr75); d50.append(v50); f50.append(fr50)
                # Opening turns t = 0..9 (all lives start from near-identical upright rest)
                msq_op = float(np.mean((lv["A_ep"][e, :10] - lv["A_ep"][e - 1, :10]) ** 2))
                rop.append(math.sqrt(msq_op))
                dop.append(math.sqrt(max(0.0, msq_op - 2.0 * (0.1 ** 2))))
            def fm2(a, b):
                va = np.array(a); va = va[np.isfinite(va)]
                return f"{np.median(va):.3f}({np.mean(va):.3f}) [{np.mean(b):.2f}]" if len(va) else "nan"
            print(f"    {gname:12s} {len(glv):2d} | {fm2(d75, f75):24s} | {fm2(d50, f50):24s} | {np.median(dop):.3f}({np.mean(dop):.3f}) raw={np.median(rop):.3f}")

    # Exact actor-net movement on canonical upright opening bank (t=0..19 of ep 0..2 from all 33 lives, 1980 states!)
    S_bank_open = np.concatenate([lv["S_ep"][:3, :20, :].reshape(-1, 17) for lv in lives], axis=0)
    up_bank = np.cos(S_bank_open[:, 1]) >= 0.0
    S_bank_open = S_bank_open[up_bank]  # strictly upright opening bank

    # Fixed 16 antithetic draws for stochastic Q evaluation
    g_rng = torch.Generator(device=DEV).manual_seed(12345)
    half_e = torch.randn(8, 6, device=DEV, generator=g_rng)
    eps_bank = torch.cat([half_e, -half_e], dim=0)  # (16, 6), exact zero mean

    dm02_by_life = {}
    dm25_by_life = {}
    m02_bank_by_life = {}
    ck_metrics = {2: {}, 5: {}}

    for lv in lives:
        ba = birth_actors[(lv["q_width"], lv["act_width"])]
        with torch.no_grad():
            sb = torch.from_numpy(S_bank_open.astype(np.float32)).to(DEV)
            mb_bank = ba.net(sb.clamp(-10.0, 10.0)).clamp(-1.0, 1.0).cpu().numpy()
        m_ck = {}
        for ep_ck in (2, 5):
            p_ck = os.path.join(lv["dir"], f"ckpt_ep{ep_ck:02d}.pt")
            actor, worth, om, os_, rho, gam, step, aw, qw = load_ckpt_nets(p_ck)
            m_b, _, _, _ = eval_actor_worth(actor, worth, om, os_, S_bank_open, None, eps_bank)
            m_ck[ep_ck] = m_b

            # Critic evaluation on own lived rows of ep 0..ep_ck, plus unseen opening of ep_ck+1 (t=0..19)
            S_all = lv["S_ep"][: ep_ck + 1].reshape(-1, 17)
            A_all = lv["A_ep"][: ep_ck + 1].reshape(-1, 6)
            R_all = lv["R_ep"][: ep_ck + 1].reshape(-1)
            up_all = lv["up90"][: ep_ck + 1].reshape(-1)
            vx_all = lv["vx_ep"][: ep_ck + 1].reshape(-1)

            S_up = S_all[up_all]; A_up = A_all[up_all]
            S_bk = S_all[~up_all]; A_bk = A_all[~up_all]
            S_fast = S_all[up_all & (vx_all > 0.5)]
            S_op_next = lv["S_ep"][ep_ck + 1, :20, :]
            S_op_next = S_op_next[np.cos(S_op_next[:, 1]) >= 0.0]

            _, q_all_det, _, _ = eval_actor_worth(actor, worth, om, os_, S_all, None, eps_bank)
            q_std = float(np.std(q_all_det))

            res_up = eval_actor_worth(actor, worth, om, os_, S_up, A_up, eps_bank)
            res_bk = eval_actor_worth(actor, worth, om, os_, S_bk, A_bk, eps_bank) if len(S_bk) >= 20 else None
            res_op = eval_actor_worth(actor, worth, om, os_, S_op_next, None, eps_bank) if len(S_op_next) >= 5 else None
            res_fast = eval_actor_worth(actor, worth, om, os_, S_fast, None, eps_bank) if len(S_fast) >= 5 else None

            # Realized pay in ep_ck (the episode just finished before checkpoint)
            u_e = lv["up90"][ep_ck]
            r_up_e = float(lv["R_ep"][ep_ck, u_e].mean()) if u_e.sum() >= 5 else float("nan")
            r_bk_e = float(lv["R_ep"][ep_ck, ~u_e].mean()) if (~u_e).sum() >= 20 else float("nan")

            # Also evaluate ckpt critic at ep_ck+1 opening comparing own m_ck vs m_birth
            with torch.no_grad():
                so = torch.from_numpy(S_op_next.astype(np.float32)).to(DEV)
                sno = ((so - om[None, :]) / os_[None, :]).clamp(-10.0, 10.0)
                m_own_o = actor.net(sno).clamp(-1.0, 1.0)
                m_bir_o = ba.net(so.clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
                q_own_o = float(worth.net(torch.cat([sno, m_own_o], -1))[..., 0].mean().item())
                q_bir_o = float(worth.net(torch.cat([sno, m_bir_o], -1))[..., 0].mean().item())

            ck_metrics[ep_ck][lv["name"]] = dict(
                rho=rho, gam=gam, q_std=q_std, n_up=len(S_up), n_bk=len(S_bk),
                q_up=float(res_up[1].mean()) if res_up else float("nan"),
                q_up_st=float(res_up[2].mean()) if res_up else float("nan"),
                q_up_liv=float(res_up[3].mean()) if res_up else float("nan"),
                q_bk=float(res_bk[1].mean()) if res_bk else float("nan"),
                q_bk_st=float(res_bk[2].mean()) if res_bk else float("nan"),
                q_bk_liv=float(res_bk[3].mean()) if res_bk else float("nan"),
                q_op_next=float(res_op[1].mean()) if res_op else float("nan"),
                q_fast=float(res_fast[1].mean()) if res_fast else float("nan"),
                n_fast=len(S_fast),
                r_up_e=r_up_e, r_bk_e=r_bk_e,
                q_own_o=q_own_o, q_bir_o=q_bir_o,
                sat_bank=float((np.abs(m_b) >= 0.99).mean()),
                abs_bank=float(np.abs(m_b).mean()),
            )
        m02_bank_by_life[lv["name"]] = m_ck[2]
        dm02_by_life[lv["name"]] = (m_ck[2] - mb_bank).reshape(-1)
        dm25_by_life[lv["name"]] = (m_ck[5] - m_ck[2]).reshape(-1)

    # Mean risen m02_bank and dm02 direction
    risen_names = [lv["name"] for lv in by_cls["level"]]
    back_names = [lv["name"] for lv in by_cls["on_back"]]
    mean_dm02_risen = np.mean([dm02_by_life[n] for n in risen_names], axis=0)
    mean_dm02_back = np.mean([dm02_by_life[n] for n in back_names], axis=0)
    mean_m02_risen_bank = np.mean([m02_bank_by_life[n] for n in risen_names], axis=0)

    def cos_sim(u, v):
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        return float(np.dot(u, v) / (nu * nv)) if nu > 0 and nv > 0 else float("nan")

    print(f"\n  [Exact actor-net movement on canonical upright opening bank (n={len(S_bank_open)} states, t=0..19)]")
    print(f"    {'group':12s} n  | {'||m02-m0|| rms':15s} {'||m05-m02|| rms':15s} | {'cos(dm02,risen)':16s} {'cos(dm02,back)':15s} | {'|m02|':6s} {'sat02':6s}")
    for gname, glv in groups:
        rm02 = [float(np.sqrt(np.mean(dm02_by_life[lv["name"]] ** 2))) for lv in glv]
        rm25 = [float(np.sqrt(np.mean(dm25_by_life[lv["name"]] ** 2))) for lv in glv]
        c_ris, c_bk = [], []
        for lv in glv:
            v = dm02_by_life[lv["name"]]
            if gname == "level":
                other = np.mean([dm02_by_life[n] for n in risen_names if n != lv["name"]], axis=0)
                c_ris.append(cos_sim(v, other))
            else:
                c_ris.append(cos_sim(v, mean_dm02_risen))
            if gname == "on_back":
                other_b = np.mean([dm02_by_life[n] for n in back_names if n != lv["name"]], axis=0)
                c_bk.append(cos_sim(v, other_b))
            else:
                c_bk.append(cos_sim(v, mean_dm02_back))
        ab = [ck_metrics[2][lv["name"]]["abs_bank"] for lv in glv]
        sa = [ck_metrics[2][lv["name"]]["sat_bank"] for lv in glv]
        print(f"    {gname:12s} {len(glv):2d} | {np.median(rm02):.3f} ({np.mean(rm02):.3f})   {np.median(rm25):.3f} ({np.mean(rm25):.3f})   | "
              f"{np.median(c_ris):+.3f} ({np.mean(c_ris):+.3f})   {np.median(c_bk):+.3f} ({np.mean(c_bk):+.3f})  | {np.mean(ab):.3f}  {np.mean(sa):.3f}")

    # 1C. Critic comparison at ckpt_ep02 (step=3000) and ckpt_ep05 (step=6000)
    for ep_ck in (2, 5):
        print(f"\n--- 1C. Critic at ckpt_ep{ep_ck:02d}.pt (step={(ep_ck+1)*1000}): upright vs crawl worth ---")
        print(f"  {'group':12s} n(bk) | {'rho med':8s} {'q_up med':9s} {'q_bk med':9s} {'Dq=up-bk med(mean)':19s} {'Dq/qstd':8s} {'Dq<0':6s} | "
              f"{'q_op_nxt':8s} {'q_st Dq':8s} {'r_up':6s} {'r_bk':6s} | {'q(own-bir)':10s}")
        for gname, glv in groups:
            ms = [ck_metrics[ep_ck][lv["name"]] for lv in glv]
            with_bk = [m for m in ms if np.isfinite(m["q_bk"])]
            dq = np.array([m["q_up"] - m["q_bk"] for m in with_bk])
            dq_st = np.array([m["q_up_st"] - m["q_bk_st"] for m in with_bk])
            dq_z = np.array([(m["q_up"] - m["q_bk"]) / max(m["q_std"], 1e-6) for m in with_bk])
            q_up = np.array([m["q_up"] for m in ms])
            q_bk = np.array([m["q_bk"] for m in with_bk])
            rhos = np.array([m["rho"] for m in ms])
            qop = np.array([m["q_op_next"] for m in ms])
            ru = np.array([m["r_up_e"] for m in ms]); ru = ru[np.isfinite(ru)]
            rb = np.array([m["r_bk_e"] for m in ms]); rb = rb[np.isfinite(rb)]
            qob = np.array([m["q_own_o"] - m["q_bir_o"] for m in ms])
            if len(with_bk):
                dq_s = f"{np.median(dq):+7.2f}({np.mean(dq):+7.2f})"
                dqz_s = f"{np.median(dq_z):+6.2f}"
                neg_s = f"{int(np.sum(dq < 0)):2d}/{len(dq):2d}"
                qb_s = f"{np.median(q_bk):+8.2f}"
                dqs_s = f"{np.median(dq_st):+7.2f}"
            else:
                dq_s = "       nan         "; dqz_s = "  nan "; neg_s = " 0/ 0"; qb_s = "     nan"; dqs_s = "    nan"
            print(f"  {gname:12s} {len(ms):2d}({len(with_bk):2d})| {np.median(rhos):+7.3f} {np.median(q_up):+8.2f} {qb_s} {dq_s:19s} {dqz_s:8s} {neg_s:6s} | "
                  f"{np.median(qop):+8.2f} {dqs_s:8s} {(np.median(ru) if len(ru) else np.nan):+6.2f} {(np.median(rb) if len(rb) else np.nan):+6.2f} | {np.median(qob):+9.2f}")

        if ep_ck == 2:
            print("\n  [Per-life ckpt_ep02 detail for all 8 BACK lives (and split by gamma for RISEN)]")
            print(f"    {'life':20s} gam   n_up n_bk | {'rho':7s} {'q_up':8s} {'q_bk':8s} {'Dq=up-bk':9s} {'Dq/qsd':7s} {'q_op3':8s} {'q_fast':8s} | {'imp_r_up':8s} {'imp_r_bk':8s} | {'r_up2':6s} {'r_bk2':6s}")
            for lv in by_cls["on_back"]:
                m = ck_metrics[2][lv["name"]]
                dq = m["q_up"] - m["q_bk"]
                imp_u = m["rho"] + (1.0 - m["gam"]) * m["q_up"] if m["gam"] < 1.0 else float("nan")
                imp_b = m["rho"] + (1.0 - m["gam"]) * m["q_bk"] if m["gam"] < 1.0 else float("nan")
                print(f"    {lv['name']:20s} {m['gam']:.3f} {m['n_up']:4d} {m['n_bk']:4d} | {m['rho']:+7.3f} {m['q_up']:+8.2f} {m['q_bk']:+8.2f} {dq:+9.2f} "
                      f"{dq/max(m['q_std'],1e-6):+7.2f} {m['q_op_next']:+8.2f} {m['q_fast']:+8.2f} | {imp_u:+8.3f} {imp_b:+8.3f} | {m['r_up_e']:+6.2f} {m['r_bk_e']:+6.2f}")
            print("  [Risen ckpt_ep02 split by gamma (lives with >=20 back turns in ep 0..2)]")
            for gval in sorted({lv["gamma"] for lv in by_cls["level"]}):
                sub = [ck_metrics[2][lv["name"]] for lv in by_cls["level"] if abs(lv["gamma"] - gval) < 1e-6]
                wb = [m for m in sub if np.isfinite(m["q_bk"])]
                if wb:
                    dq = np.array([m["q_up"] - m["q_bk"] for m in wb])
                    dqz = np.array([(m["q_up"] - m["q_bk"]) / max(m["q_std"], 1e-6) for m in wb])
                    print(f"    level gamma={gval:.3f} (n={len(sub)}, with_bk={len(wb)}): rho_med={np.median([m['rho'] for m in wb]):+.3f} "
                          f"q_up={np.median([m['q_up'] for m in wb]):+.2f} q_bk={np.median([m['q_bk'] for m in wb]):+.2f} "
                          f"Dq={np.median(dq):+.2f} (Dq/qsd={np.median(dqz):+.2f}, Dq>0: {int(np.sum(dq>0))}/{len(dq)})")
                else:
                    print(f"    level gamma={gval:.3f} (n={len(sub)}, with_bk=0): rho_med={np.median([m['rho'] for m in sub]):+.3f} q_up={np.median([m['q_up'] for m in sub]):+.2f}")

    # Also check: at ckpt_ep02 on ep 3 opening (t=0..19), does a BACK life's critic prefer its own m02 or mean_risen m02?
    print("\n  [Diagnostic: at ckpt_ep02, on ep 3 upright opening (t=0..19), does back critic prefer own m02 vs mean risen m02?]")
    # Evaluate on common ep 3 opening states? Better: each back life's OWN ep 3 opening t=0..19, using mean of all risen actors at those exact states!
    risen_actors_02 = []
    for lv in by_cls["level"]:
        a, _, om, os_, _, _, _, _, _ = load_ckpt_nets(os.path.join(lv["dir"], "ckpt_ep02.pt"))
        risen_actors_02.append((a, om, os_))
    diffs_own_vs_ris = []
    for lv in by_cls["on_back"]:
        a_b, w_b, om_b, os_b, _, _, _, _, _ = load_ckpt_nets(os.path.join(lv["dir"], "ckpt_ep02.pt"))
        so = lv["S_ep"][3, :20, :]
        so = so[np.cos(so[:, 1]) >= 0.0]
        with torch.no_grad():
            st = torch.from_numpy(so.astype(np.float32)).to(DEV)
            snb = ((st - om_b[None, :]) / os_b[None, :]).clamp(-10.0, 10.0)
            m_own = a_b.net(snb).clamp(-1.0, 1.0)
            q_own = float(w_b.net(torch.cat([snb, m_own], -1))[..., 0].mean().item())
            q_ris_each = []
            for a_r, om_r, os_r in risen_actors_02:
                snr = ((st - om_r[None, :]) / os_r[None, :]).clamp(-10.0, 10.0)
                m_r = a_r.net(snr).clamp(-1.0, 1.0)
                q_ris_each.append(float(w_b.net(torch.cat([snb, m_r], -1))[..., 0].mean().item()))
            q_ris_mean = float(np.mean(q_ris_each))
            diffs_own_vs_ris.append(q_own - q_ris_mean)
            print(f"    {lv['name']:20s}: q_self(m_own)={q_own:+7.2f} vs mean q_self(m_risen)={q_ris_mean:+7.2f} | diff={q_own-q_ris_mean:+7.2f}")
    print(f"    Back critic prefers own m02 over risen m02 in {sum(d > 0 for d in diffs_own_vs_ris)}/8 back lives (med diff={np.median(diffs_own_vs_ris):+.2f})")

    # =================================================================================
    # SECTION 2: AT LAST EPISODE BEFORE SETTLING — MATCHED U_cum vs MATCHED EPISODE
    # =================================================================================
    print("\n================ SECTION 2: MATCHED UPRIGHT TURNS (U_cum) vs MATCHED EPISODE ================", flush=True)
    # Precompute flattened arrays for fast exact prefix matching
    for lv in lives:
        lv["up_flat"] = lv["up90"].reshape(-1)
        lv["vx_flat"] = lv["vx_ep"].reshape(-1)
        lv["r_flat"] = lv["R_ep"].reshape(-1)
        e_set_U, e_pre_U, e_set_R, e_pre_R = find_settling_eps(lv["U_ep"], lv["bk_frac"], lv["er"])
        lv["e_set_U"], lv["e_pre_U"], lv["e_set_R"], lv["e_pre_R"] = e_set_U, e_pre_U, e_set_R, e_pre_R

    print("\n--- 2A. Settling moments of all 8 BACK lives ---")
    print(f"  {'life':20s} | {'e_set_U (e_pre)':15s} {'U_cum(pre_U)':12s} | {'e_set_R (e_pre)':15s} {'U_cum(pre_R)':12s} | {'first_fall_t':12s}")
    for lv in by_cls["on_back"]:
        u_pre_U = int(lv["U_ep"][: lv["e_pre_U"] + 1].sum())
        u_pre_R = int(lv["U_ep"][: lv["e_pre_R"] + 1].sum())
        print(f"  {lv['name']:20s} | ep {lv['e_set_U']:2d} (pre {lv['e_pre_U']:2d})   {u_pre_U:6d}       | "
              f"ep {lv['e_set_R']:2d} (pre {lv['e_pre_R']:2d})   {u_pre_R:6d}       | {lv['L_open'][0]:4d}")

    def run_matched_comparison(label: str, get_T_b):
        print(f"\n--- 2B. {label} ---")
        metrics_keys = ["b20", "b50", "mvx", "mvx100", "mr100", "f_gt1"]
        per_life_rows = []
        agg = {k: dict(b=[], r_ep=[], r_u=[], pct_ep=[], pct_u=[]) for k in metrics_keys}
        T_b_list, T_r_med_list, U_b_list = [], [], []
        for lv in by_cls["on_back"]:
            T_b = get_T_b(lv)
            U_b = int(lv["up_flat"][:T_b].sum())
            mb = prefix_upright_metrics(lv["vx_flat"], lv["r_flat"], lv["up_flat"], T_b)
            # Evaluate every risen life at (a) same T_b [matched ep], (b) exact T_r(U_b) [matched U_cum]
            mr_ep = [prefix_upright_metrics(r["vx_flat"], r["r_flat"], r["up_flat"], T_b) for r in by_cls["level"]]
            Tr_list = [turn_at_cum_upright(r["up_flat"], U_b) for r in by_cls["level"]]
            mr_u = [prefix_upright_metrics(r["vx_flat"], r["r_flat"], r["up_flat"], Tr) for r, Tr in zip(by_cls["level"], Tr_list)]
            T_b_list.append(T_b); T_r_med_list.append(float(np.median(Tr_list))); U_b_list.append(U_b)

            row_d = dict(name=lv["name"], T_b=T_b, U_b=U_b, Tr_med=float(np.median(Tr_list)),
                         Ur_ep_med=float(np.median([m["n_u"] for m in mr_ep])))
            for k in metrics_keys:
                bval = mb[k]
                re_vals = np.array([m[k] for m in mr_ep], dtype=float)
                ru_vals = np.array([m[k] for m in mr_u], dtype=float)
                p_ep = pct_rank(bval, re_vals)
                p_u = pct_rank(bval, ru_vals)
                agg[k]["b"].append(bval)
                agg[k]["r_ep"].append(float(np.nanmedian(re_vals)))
                agg[k]["r_u"].append(float(np.nanmedian(ru_vals)))
                agg[k]["pct_ep"].append(p_ep)
                agg[k]["pct_u"].append(p_u)
                row_d[k] = (bval, float(np.nanmedian(re_vals)), float(np.nanmedian(ru_vals)), p_ep, p_u)
            per_life_rows.append(row_d)

        print(f"  Timing/exposure: back T_b med={np.median(T_b_list):.0f} (U_b med={np.median(U_b_list):.0f}) | "
              f"risen at same ep U_r med={np.median([r['Ur_ep_med'] for r in per_life_rows]):.0f} | "
              f"risen at same U_b T_r med={np.median(T_r_med_list):.0f}")
        print(f"  {'metric':8s} | {'back med':9s} | {'ris(ep) med':11s} {'gap_ep':8s} {'pct_ep':7s} {'AUROC_ep':8s} | "
              f"{'ris(U) med':10s} {'gap_U':8s} {'pct_U':7s} {'AUROC_U':8s} | {'gap_closed':10s}")
        for k in metrics_keys:
            bv = np.array(agg[k]["b"], dtype=float)
            rev = np.array(agg[k]["r_ep"], dtype=float)
            ruv = np.array(agg[k]["r_u"], dtype=float)
            pe = np.array(agg[k]["pct_ep"], dtype=float)
            pu = np.array(agg[k]["pct_u"], dtype=float)
            # Paired gaps per back life (risen_med - back)
            gap_ep = float(np.nanmedian(rev - bv))
            gap_u = float(np.nanmedian(ruv - bv))
            closed = 100.0 * (1.0 - gap_u / gap_ep) if abs(gap_ep) > 1e-6 else float("nan")
            # For AUROC across the 8 back vs 20 risen: use pooled risen at median T_b / per-back rank mean!
            # Exact rank-based AUROC equivalent = mean(1 - pct/100) for P(risen > back)!
            auc_ep = float(np.nanmean(1.0 - pe / 100.0))
            auc_u = float(np.nanmean(1.0 - pu / 100.0))
            print(f"  {k:8s} | {np.nanmedian(bv):+9.3f} | {np.nanmedian(rev):+11.3f} {gap_ep:+8.3f} {np.nanmedian(pe):5.1f}%  {auc_ep:8.3f} | "
                  f"{np.nanmedian(ruv):+10.3f} {gap_u:+8.3f} {np.nanmedian(pu):5.1f}%  {auc_u:8.3f} | {closed:+8.1f}%")

        print("  Per-life detail (b20 & mvx100):")
        print(f"    {'life':20s} {'T_b':5s} {'U_b':5s} {'Tr':5s} | {'b20: bk / r(ep) [p%] / r(U) [p%]':35s} | {'mvx100: bk / r(ep) [p%] / r(U) [p%]':35s}")
        for r in per_life_rows:
            b, re_, ru_, pe, pu = r["b20"]
            b2, re2, ru2, pe2, pu2 = r["mvx100"]
            print(f"    {r['name']:20s} {r['T_b']:5d} {r['U_b']:5d} {r['Tr_med']:5.0f} | "
                  f"{b:+5.2f} / {re_:+5.2f} [{pe:4.0f}%] / {ru_:+5.2f} [{pu:4.0f}%]   | "
                  f"{b2:+5.2f} / {re2:+5.2f} [{pe2:4.0f}%] / {ru2:+5.2f} [{pu2:4.0f}%]")

    run_matched_comparison("PRIMARY: end of e_pre_U (last ep before 5 consecutive eps with U_ep < 100)",
                           lambda lv: (lv["e_pre_U"] + 1) * 1000)
    run_matched_comparison("SENSITIVITY: end of e_pre_R (last ep before back life reaches ep_ret >= 400)",
                           lambda lv: (lv["e_pre_R"] + 1) * 1000)
    for e_fix in [0, 1, 2, 3]:
        run_matched_comparison(f"FIXED EPISODE: end of ep {e_fix} (T_b = {(e_fix+1)*1000})",
                               lambda lv, ef=e_fix: (ef + 1) * 1000)
    # Zero-back-interference diagnostic: BEFORE each back life's very first fall (T_b = L_open[0])!
    run_matched_comparison("BEFORE FIRST FALL (ZERO BACK TURNS): T_b = L_open(ep 0) — pure upright, equal T and equal U",
                           lambda lv: int(lv["L_open"][0]))

    # Within-setting matched U_cum check for back lives whose setting also has risen lives
    print("\n--- 2C. Within-setting matched U_cum check (exact same algorithm/hyperparams, end of e_pre_U) ---")
    for lv in by_cls["on_back"]:
        same_cfg_risen = [r for r in by_cls["level"] if r["cfg"] == lv["cfg"]]
        if not same_cfg_risen:
            # Also match v5_carry1 against v3_w32_g99 (identical algorithm) if applicable
            continue
        T_b = (lv["e_pre_U"] + 1) * 1000
        U_b = int(lv["up_flat"][:T_b].sum())
        mb = prefix_upright_metrics(lv["vx_flat"], lv["r_flat"], lv["up_flat"], T_b)
        mr_ep = [prefix_upright_metrics(r["vx_flat"], r["r_flat"], r["up_flat"], T_b) for r in same_cfg_risen]
        mr_u = [prefix_upright_metrics(r["vx_flat"], r["r_flat"], r["up_flat"], turn_at_cum_upright(r["up_flat"], U_b)) for r in same_cfg_risen]
        print(f"  {lv['name']:20s} ({lv['cfg']}, {len(same_cfg_risen)} risen twins) e_pre_U={lv['e_pre_U']} U_b={U_b}: "
              f"b20 bk={mb['b20']:+.2f} vs twins(ep)={[round(m['b20'],2) for m in mr_ep]} vs twins(U)={[round(m['b20'],2) for m in mr_u]} | "
              f"mvx100 bk={mb['mvx100']:+.2f} vs twins(U)={[round(m['mvx100'],2) for m in mr_u]}")

    # =================================================================================
    # SECTION 3: WHAT WAS GIVEN UP AT SETTLING (100-TURN COST vs CRAWL THEN)
    # =================================================================================
    print("\n================ SECTION 3: WHAT WAS GIVEN UP AT SETTLING (100-TURN COST) ================", flush=True)
    for tag, e_pre_key, e_set_key in [("PRIMARY (e_pre_U -> e_set_U)", "e_pre_U", "e_set_U"),
                                       ("SENSITIVITY (e_pre_R -> e_set_R)", "e_pre_R", "e_set_R")]:
        print(f"\n--- 3A. {tag} ---")
        print(f"  {'life':20s} pre->set | {'R100_up(pre)':12s} {'R100_op(pre)':12s} {'R100_bk(pre)':12s} {'R100_bk(set)':12s} | "
              f"{'Cost(set-pre)':13s} {'Cost(same pre)':14s} {'Cost(same set)':14s} | {'dVx100':8s} {'dTrq100':8s}")
        c_sp, c_pp, c_ss, r_up_l, r_bk_l, dvx_l = [], [], [], [], [], []
        for lv in by_cls["on_back"]:
            ep_p, ep_s = lv[e_pre_key], lv[e_set_key]
            u_p, u_s = lv["up90"][ep_p], lv["up90"][ep_s]
            r_up_p = 100.0 * float(lv["R_ep"][ep_p, u_p].mean()) if u_p.sum() > 0 else float("nan")
            r_op_p = float(lv["R_ep"][ep_p, :100].sum()) if lv["L_open"][ep_p] >= 100 else float("nan")
            r_bk_p = 100.0 * float(lv["R_ep"][ep_p, ~u_p].mean()) if (~u_p).sum() > 0 else float("nan")
            r_up_s = 100.0 * float(lv["R_ep"][ep_s, u_s].mean()) if u_s.sum() > 0 else float("nan")
            r_bk_s = 100.0 * float(lv["R_ep"][ep_s, ~u_s].mean()) if (~u_s).sum() > 0 else float("nan")
            cost_sp = r_bk_s - r_up_p
            cost_pp = r_bk_p - r_up_p
            cost_ss = r_bk_s - r_up_s
            # Speed vs torque cost breakdown for set_bk - pre_up
            vx_up_p = 100.0 * float(lv["vx_ep"][ep_p, u_p].mean()) if u_p.sum() > 0 else float("nan")
            vx_bk_s = 100.0 * float(lv["vx_ep"][ep_s, ~u_s].mean()) if (~u_s).sum() > 0 else float("nan")
            dvx = vx_bk_s - vx_up_p
            dtrq = cost_sp - dvx  # since r = vx - 0.1*||a||^2 -> r_bk - r_up = (vx_bk - vx_up) + (trq_up - trq_bk)
            c_sp.append(cost_sp); c_pp.append(cost_pp); c_ss.append(cost_ss)
            r_up_l.append(r_up_p); r_bk_l.append(r_bk_s); dvx_l.append(dvx)
            print(f"  {lv['name']:20s}  {ep_p:2d} -> {ep_s:2d} | {r_up_p:+10.1f}   {r_op_p:+10.1f}   {r_bk_p:+10.1f}   {r_bk_s:+10.1f}   | "
                  f"{cost_sp:+11.1f}   {cost_pp:+12.1f}   {cost_ss:+12.1f}   | {dvx:+7.1f}  {dtrq:+7.1f}")
        c_sp = np.array(c_sp); c_pp = np.array(c_pp); c_ss = np.array(c_ss)
        print(f"  SUMMARY: R100_up(pre) med={np.nanmedian(r_up_l):+.1f} | R100_bk(set) med={np.nanmedian(r_bk_l):+.1f} | "
              f"Cost(set-pre) med={np.nanmedian(c_sp):+.1f} (mean={np.nanmean(c_sp):+.1f}, range [{np.nanmin(c_sp):+.1f}, {np.nanmax(c_sp):+.1f}], >0: {int(np.sum(c_sp>0))}/8)")
        print(f"           Cost(same pre) med={np.nanmedian(c_pp):+.1f} (>0: {int(np.sum(c_pp>0))}/8) | "
              f"Cost(same set) med={np.nanmedian(c_ss):+.1f} (>0: {int(np.sum(c_ss>0))}/8)")

    print("\n--- 3B. Fixed-episode 100-turn cost (R100_bk - R100_up) in BACK lives across ep 0..4 ---")
    for e in range(5):
        ru = [100.0 * float(lv["R_ep"][e, lv["up90"][e]].mean()) for lv in by_cls["on_back"] if lv["U_ep"][e] > 0]
        rb = [100.0 * float(lv["R_ep"][e, ~lv["up90"][e]].mean()) for lv in by_cls["on_back"] if lv["U_ep"][e] < 1000]
        cc = [100.0 * (float(lv["R_ep"][e, ~lv["up90"][e]].mean()) - float(lv["R_ep"][e, lv["up90"][e]].mean()))
              for lv in by_cls["on_back"] if 0 < lv["U_ep"][e] < 1000]
        print(f"  ep {e}: R100_up med={np.median(ru):+6.1f} | R100_bk med={np.median(rb):+6.1f} | "
              f"Cost(bk-up) med={np.median(cc):+6.1f} (mean={np.mean(cc):+6.1f}, range [{np.min(cc):+.1f}, {np.max(cc):+.1f}], >0: {sum(x>0 for x in cc)}/{len(cc)})")

    print(f"\nDone in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
