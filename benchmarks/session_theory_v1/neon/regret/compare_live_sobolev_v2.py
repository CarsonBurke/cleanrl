"""Complete paired analysis & item 93 probe readout for one_life_sobolev_v2 (combined D=16 metrics.pt & probes.pt).

CPU-only (< 1s). Reads `/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2/{metrics,probes}.pt`.
"""
import math
import os
import sys
import numpy as np
import torch

OBS_NAMES = ("rootz", "rooty", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot",
             "vx", "vz", "wy", "w_bt", "w_bs", "w_bf", "w_ft", "w_fs", "w_ff")


def mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    se = float(x.std(ddof=1) / len(x) ** 0.5) if len(x) > 1 else 0.0
    return float(x.mean()), se


def fmt_ms(x, dec=1):
    m, se = mean_se(x)
    med = float(np.nanmedian(x))
    return f"{m:+.{dec}f} ± {se:.{dec}f} (med {med:+.{dec}f})"


def item93_stats(Y: np.ndarray):
    """Y: (T, Dh, P, C) float64 trajectory of fixed-probe outputs.

    Returns per-copy (Dh,) arrays:
      net_sq  = ||Y[-1] - Y[0]||^2 summed over probes & coords
      step_sq = sum_t ||Y[t+1] - Y[t]||^2
      diff    = net_sq - step_sq  (mean 0 under honest belief; <0 dithering, >0 lag/drift)
      pos_frac = fraction of steps with Z_t = <Y_t - Y_0, Y_{t+1} - Y_t> > 0 (for t >= 1)
    """
    net_sq = np.square(Y[-1] - Y[0]).sum(axis=(1, 2))
    dY = np.diff(Y, axis=0)  # (T-1, Dh, P, C)
    step_sq = np.square(dY).sum(axis=(0, 2, 3))
    diff = net_sq - step_sq
    # Z_t for t = 1..T-2 (t=0 has Y_0 - Y_0 = 0 identically)
    Z = ((Y[1:-1] - Y[0:1]) * dY[1:]).sum(axis=(2, 3))  # (T-2, Dh)
    pos_frac = (Z > 0).mean(axis=0)
    # Exact symmetric-move martingale log10(E) = log10(2^(p+n) p! n! / (p+n+1)!)
    log10_E = np.zeros(Y.shape[1], dtype=np.float64)
    for d in range(Y.shape[1]):
        p = int((Z[:, d] > 0).sum())
        n = int((Z[:, d] < 0).sum())
        m = p + n
        if m > 0:
            logE = m * math.log(2.0) + math.lgamma(p + 1) + math.lgamma(n + 1) - math.lgamma(m + 2)
            log10_E[d] = logE / math.log(10.0)
    return net_sq, step_sq, diff, pos_frac, log10_E


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2"
    M = torch.load(os.path.join(out_dir, "metrics.pt"), map_location="cpu", weights_only=False)
    P = torch.load(os.path.join(out_dir, "probes.pt"), map_location="cpu", weights_only=False)

    seeds = M["pair_seeds"]
    Dh = len(seeds)
    D = 2 * Dh
    H = M["hist"]
    n_eps = H["ret"].shape[1]
    late_start = max(0, n_eps - 50)

    tp, ts = M["tot_rets"][:Dh], M["tot_rets"][Dh:]
    lp, ls = M["late50"][:Dh], M["late50"][Dh:]

    print(f"=== PAIRED LIVE ANALYSIS: {os.path.basename(out_dir)} (D={D}: {Dh} plain + {Dh} sobolev, eps={n_eps}, late={late_start}..{n_eps-1}) ===\n")
    print("1. PRIMARY SCORE METRICS (Lead e71de489/fc8e2aae fixed rule: claim only beyond 2 SE)")
    print(f"  total return (k): plain   mean={tp.mean()/1e3:6.1f} ± {tp.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(tp)/1e3:6.1f})")
    print(f"                    sobolev mean={ts.mean()/1e3:6.1f} ± {ts.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(ts)/1e3:6.1f})")
    print(f"  paired dTot (k):  {fmt_ms((ts - tp)/1e3, 1)} | sob > plain in {(ts > tp).sum()}/{Dh}")
    if np.all(tp > 0) and np.all(ts > 0):
        lrat = np.log(ts / tp)
        m_lr, se_lr = mean_se(lrat)
        t_lr = m_lr / max(se_lr, 1e-12)
        verdict = "SOBOLEV > PLAIN (> +2 SE)" if t_lr > 2.0 else ("PLAIN > SOBOLEV (< -2 SE)" if t_lr < -2.0 else "UNDECIDED (within 2 SE)")
        print(f"  log(tot_sob/tot_plain): {fmt_ms(lrat, 3)} | t={t_lr:+.2f} | exp={np.exp(m_lr):.3f}x | VERDICT: {verdict}")
    else:
        print(f"  log(tot_sob/tot_plain): non-positive total returns (plain<=0: {(tp<=0).sum()}, sob<=0: {(ts<=0).sum()})")

    print(f"\n  late-50 ({late_start}..{n_eps-1}): plain   mean={lp.mean():+6.0f} ± {lp.std(ddof=1)/Dh**0.5:4.0f} (med {np.median(lp):+6.0f}) | stuck (<2500): {M['stuck_plain']}/{Dh}")
    print(f"                    sobolev mean={ls.mean():+6.0f} ± {ls.std(ddof=1)/Dh**0.5:4.0f} (med {np.median(ls):+6.0f}) | stuck (<2500): {M['stuck_sob']}/{Dh}")
    print(f"  paired dLate50:   {fmt_ms(ls - lp, 0)} | sob > plain in {(ls > lp).sum()}/{Dh}")
    if np.all(lp > 0) and np.all(ls > 0):
        lrl = np.log(ls / lp)
        m_ll, se_ll = mean_se(lrl)
        print(f"  log(late50_sob/plain):  {fmt_ms(lrl, 3)} | t={m_ll/max(se_ll,1e-12):+.2f} | exp={np.exp(m_ll):.3f}x")

    print("\n  Per-pair breakdown:")
    print(f"  {'pair':4s} {'seed':4s} | {'tot_P(k)':8s} {'tot_S(k)':8s} {'log(S/P)':8s} | {'late_P':7s} {'late_S':7s} | {'V0/R_P':6s} {'V0/R_S':6s} | {'sR2_P':6s} {'sR2_S':6s} | {'dV_P':5s} {'dV_S':5s}")
    for i in range(Dh):
        lr_i = f"{np.log(ts[i]/tp[i]):+8.3f}" if (tp[i] > 0 and ts[i] > 0) else "     nan"
        vr_p, vr_s = np.nanmedian(H["v0_over_ret"][i, 30:]), np.nanmedian(H["v0_over_ret"][Dh + i, 30:])
        sr_p, sr_s = np.nanmedian(H["slope_r2"][i, 30:]), np.nanmedian(H["slope_r2"][Dh + i, 30:])
        dv_p, dv_s = np.nanmedian(H["dv_dns_rms"][i, 30:]), np.nanmedian(H["dv_dns_rms"][Dh + i, 30:])
        print(f"  p{i:<3d} {seeds[i]:4d} | {tp[i]/1e3:8.1f} {ts[i]/1e3:8.1f} {lr_i} | {lp[i]:+7.0f} {ls[i]:+7.0f} | {vr_p:6.3f} {vr_s:6.3f} | {sr_p:+6.3f} {sr_s:+6.3f} | {dv_p:5.1f} {dv_s:5.1f}")

    print("\n2. LEARNING CURVE BY EPISODE BAND (mean ± SE across 8 copies, med)")
    for a, b in ((0, 5), (5, 15), (15, 30), (30, 50), (50, 75), (75, n_eps)):
        rp = H["ret"][:Dh, a:b].mean(axis=1)
        rs = H["ret"][Dh:, a:b].mean(axis=1)
        print(f"  ep {a:2d}..{b-1:2d}: plain {rp.mean():+6.0f}±{rp.std(ddof=1)/Dh**0.5:4.0f} ({np.median(rp):+6.0f}) | sob {rs.mean():+6.0f}±{rs.std(ddof=1)/Dh**0.5:4.0f} ({np.median(rs):+6.0f}) | diff {fmt_ms(rs - rp, 0)}")

    print("\n3. INSIDE-LIFE (i): CAUSAL START VALUE V_e(s_{e,0}, 1000) / R_e")
    for a, b in ((5, 15), (15, 30), (30, 50), (50, n_eps), (30, n_eps)):
        vp = np.nanmedian(H["v0_over_ret"][:Dh, a:b], axis=1)
        vs = np.nanmedian(H["v0_over_ret"][Dh:, a:b], axis=1)
        print(f"  ep {a:2d}..{b-1:2d}: plain {vp.mean():.3f}±{vp.std(ddof=1)/Dh**0.5:.3f} (med {np.median(vp):.3f}) | sob {vs.mean():.3f}±{vs.std(ddof=1)/Dh**0.5:.3f} (med {np.median(vs):.3f}) | diff {fmt_ms(vs - vp, 3)}")

    print("\n4. INSIDE-LIFE (ii): 10-EP BLOCK PROMISED RISE vs REAL RISE")
    recs = [r for r in M["block_records"] if not np.isnan(r["real_dr_blk10"]).any()]
    for label, sl in (("plain  ", slice(0, Dh)), ("sobolev", slice(Dh, D))):
        prom = np.stack([r["prom_10"][sl] for r in recs], axis=1)        # (Dh, K)
        dv0 = np.stack([r["dv0_same"][sl] for r in recs], axis=1)
        dr_b = np.stack([r["real_dr_blk10"][sl] for r in recs], axis=1)
        dr_e = np.stack([r["real_dr_ep"][sl] for r in recs], axis=1)
        cp = [np.corrcoef(prom[i], dr_b[i])[0, 1] for i in range(Dh) if np.std(prom[i]) > 1e-8 and np.std(dr_b[i]) > 1e-8]
        cv = [np.corrcoef(dv0[i], dr_b[i])[0, 1] for i in range(Dh) if np.std(dv0[i]) > 1e-8 and np.std(dr_b[i]) > 1e-8]
        print(f"  {label} ({len(recs)} blocks, ep {recs[0]['ep_from']}->{recs[-1]['ep_to']}):")
        print(f"    prom_10  : mean={prom.mean():+6.0f} (med {np.median(prom):+5.0f}) vs real_blk10 mean={dr_b.mean():+5.0f} (med {np.median(dr_b):+5.0f}) | ratio={prom.mean()/max(abs(dr_b.mean()),1):.2f} | MAE={np.abs(prom-dr_b).mean():.0f} | corr med={np.median(cp):+.3f} (pool {np.corrcoef(prom.ravel(), dr_b.ravel())[0,1]:+.3f}) | sign={(np.sign(prom)==np.sign(dr_b)).mean():.3f}")
        print(f"    dV0_same : mean={dv0.mean():+6.0f} (med {np.median(dv0):+5.0f}) vs real_blk10 mean={dr_b.mean():+5.0f} | ratio={dv0.mean()/max(abs(dr_b.mean()),1):.2f} | MAE={np.abs(dv0-dr_b).mean():.0f} | corr med={np.median(cv):+.3f} (pool {np.corrcoef(dv0.ravel(), dr_b.ravel())[0,1]:+.3f}) | sign={(np.sign(dv0)==np.sign(dr_b)).mean():.3f}")
        print(f"    single-ep: real_dR_ep mean={dr_e.mean():+5.0f} | pool corr(prom)={np.corrcoef(prom.ravel(), dr_e.ravel())[0,1]:+.3f} corr(dV0)={np.corrcoef(dv0.ravel(), dr_e.ravel())[0,1]:+.3f}")

    print("\n5. INSIDE-LIFE (iii): MISSES, SLOPES, BODY R^2, & 18 LEARNT SIZES (ep 30+ med over eps)")
    for tag in ("ep_res_rms", "slope_err_rms", "slope_r2", "dv_dns_rms", "targ_g_rms", "body_r2_ds", "body_r2_r", "rms_move_1k", "step_size"):
        xp = np.nanmedian(H[tag][:Dh, 30:], axis=1)
        xs = np.nanmedian(H[tag][Dh:, 30:], axis=1)
        print(f"  {tag:14s}: plain med={np.median(xp):7.3f} (mean {xp.mean():7.3f}) | sob med={np.median(xs):7.3f} (mean {xs.mean():7.3f}) | ratio={np.median(xs)/max(abs(np.median(xp)),1e-8):.3f}")

    print("\n  Age trajectory (Lead 71fc0e96: why does sR2 fall with age? body_r2 vs critic slope_r2 & dV_rms):")
    print(f"  {'band':9s} | {'P_sR2':6s} {'S_sR2':6s} | {'P_serr':6s} {'S_serr':6s} | {'P_dV':5s} {'S_dV':5s} {'S_tG':5s} | {'P_bR2':6s} {'S_bR2':6s} | {'P_res':5s} {'S_res':5s} | {'S_sig0':6s}")
    for a, b in ((0, 5), (5, 10), (10, 20), (20, 35), (35, 50), (50, 75), (75, n_eps)):
        med = lambda k, sl: float(np.nanmedian(H[k][sl, a:b]))
        sig0_s = float(np.nanmedian(H["sigma_18"][Dh:, a:b, 0]))
        print(
            f"  ep {a:2d}..{b-1:2d} | {med('slope_r2',slice(0,Dh)):+6.3f} {med('slope_r2',slice(Dh,D)):+6.3f} | "
            f"{med('slope_err_rms',slice(0,Dh)):6.2f} {med('slope_err_rms',slice(Dh,D)):6.2f} | "
            f"{med('dv_dns_rms',slice(0,Dh)):5.1f} {med('dv_dns_rms',slice(Dh,D)):5.1f} {med('targ_g_rms',slice(Dh,D)):5.1f} | "
            f"{med('body_r2_ds',slice(0,Dh)):6.4f} {med('body_r2_ds',slice(Dh,D)):6.4f} | "
            f"{med('ep_res_rms',slice(0,Dh)):5.2f} {med('ep_res_rms',slice(Dh,D)):5.2f} | {sig0_s:6.2f}"
        )

    print("\n  Sobolev 18 learnt working sizes sigma_m (median across 8 copies):")
    for ep_i in (19, 49, n_eps - 1):
        sig = np.median(H["sigma_18"][Dh:, ep_i, :], axis=0)
        coords = ", ".join(f"{nm}={sig[k+1]:.1f}" for k, nm in enumerate(OBS_NAMES))
        print(f"    ep {ep_i:2d}: sig0={sig[0]:5.2f} | {coords}")

    print("\n6. ITEM 93 FIXED PROBES: net^2 - sum_step^2 (all 256 probes x 18 raw body outputs, <0 dithering, >0 lag)")
    body_ep = P["body_ep"].astype(np.float64)  # (E, D, P, 18)
    v_ep = P["v_ep"].astype(np.float64)        # (E, D, P, 2)
    for label, sl in (("plain  ", slice(0, Dh)), ("sobolev", slice(Dh, D))):
        for span_name, s_ep, e_ep in (("ep  0->99", 0, n_eps), ("ep 10->99", 10, n_eps), ("ep 50->99", 50, n_eps)):
            nsq, ssq, diff, pf, l10e = item93_stats(body_ep[s_ep:e_ep, sl])
            print(f"  body [{label}] {span_name}: diff(net^2-sum^2) med={np.median(diff):+9.1f} (mean {diff.mean():+9.1f}, >0 {(diff>0).sum()}/{Dh}) | net^2={np.median(nsq):8.1f} sum^2={np.median(ssq):8.1f} | Z>0 {pf.mean():.3f} | max log10E={l10e.max():.1f}")
        # Fine 100-turn trajectories during ep 20, 60, 90
        fine = P["body_fine"]
        for f_ep in (20, 60, 90):
            keys = sorted([k for k in fine.keys() if k[0] == f_ep], key=lambda x: x[1])
            if keys and f_ep - 1 >= 0:
                seq = [body_ep[f_ep - 1, sl]] + [fine[k][sl].astype(np.float64) for k in keys]
                nsq, ssq, diff, pf, l10e = item93_stats(np.stack(seq, axis=0))
                print(f"  body [{label}] ep {f_ep:2d} (10x100t): diff med={np.median(diff):+8.2f} (>0 {(diff>0).sum()}/{Dh}) | net^2={np.median(nsq):7.2f} sum^2={np.median(ssq):7.2f} | Z>0 {pf.mean():.3f}")
        # Critic V at h=1000, 500 (saved for looks only, as rule changes)
        for hi, hname in ((0, "h1000"), (1, "h500 ")):
            nsq, ssq, diff, pf, _ = item93_stats(v_ep[10:, sl, :, hi : hi + 1])
            print(f"  V({hname}) [{label}] ep 10->99: diff med={np.median(diff):+11.0f} (>0 {(diff>0).sum()}/{Dh}) | net^2={np.median(nsq):10.0f} sum^2={np.median(ssq):10.0f}")


if __name__ == "__main__":
    main()
