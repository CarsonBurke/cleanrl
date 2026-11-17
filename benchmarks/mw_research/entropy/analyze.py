"""analyze.py writer|ppo <npz> [bin_M]: binned summaries of the entropy probes' per-write / per-update rows."""
import sys

import numpy as np

kind, path = sys.argv[1], sys.argv[2]
width = float(sys.argv[3]) * 1e6 if len(sys.argv) > 3 else 0.5e6
z = dict(np.load(path))
step = z["step"] if z["step"].ndim == 1 else z["step"][:, 0]
bins = np.floor(step / width).astype(int)


def col(k):
    v = z[k]
    return v if v.ndim == 2 else v[:, None]


def lagcorr(x):
    """lag-1 autocorrelation of the per-agent series after removing each bin's mean (fluctuation only)."""
    out = []
    for a in range(x.shape[1]):
        s = x[:, a]
        ok = np.isfinite(s)
        s = s[ok]
        if len(s) < 4:
            return np.nan
        s = s - s.mean()
        out.append((s[1:] * s[:-1]).mean() / (s.var() + 1e-30))
    return np.mean(out)


if kind == "writer":
    rows = [("H", "H"), ("conc", "conc"), ("dH_write", "dH_write"), ("fo_write", "fo_write"), ("fo_W", "fo_W"),
            ("fo_G", "fo_G"), ("half_curv", None), ("fo_perp", "fo_perp"), ("dH_pg", "dH_pg"),
            ("dH_ema09", "dH_ema09"), ("dH_ema099", "dH_ema099"), ("dH_cum", "dH_cum"), ("share_W", "share_W"),
            ("cos_dW_prev", "cos_dW_prev"), ("cos_d_g", "cos_d_g"), ("cos_d_pg", "cos_d_pg"),
            ("cos_d_ema099", "cos_d_ema099"), ("cos_d_cum", "cos_d_cum"), ("cos_dW_h", "cos_dW_h"),
            ("cos_dG_h", "cos_dG_h"), ("cos_g_h", "cos_g_h"), ("pg_up", None), ("write_up", None),
            ("lag1_cos", "lag1_cos"), ("lag4_cos", "lag4_cos"), ("lag8_cos", "lag8_cos"),
            ("lag1_perp_cos", "lag1_perp_cos"), ("lag1_cos_log_gain", "lag1_cos_log_gain"),
            ("lag1_cos_bias", "lag1_cos_bias"), ("lag1_cos_head", "lag1_cos_head"), ("lag1_cos_narrow", "lag1_cos_narrow"),
            ("x_t*x_t+1", None), ("acf1_x", None), ("c_cos_h", "c_cos_h"), ("fo_metastep", "fo_metastep"),
            ("meta_turn_cos", "meta_turn_cos"), ("gate_mean", "gate_mean"), ("gate_std", "gate_std"),
            ("gate_mean_log_gain", "gate_mean_log_gain"), ("gate_mean_head", "gate_mean_head"),
            ("corr_gate_hg", "corr_gate_hg"), ("fo_write_log_gain", "fo_write_log_gain"),
            ("fo_write_bias", "fo_write_bias"), ("fo_write_head", "fo_write_head"), ("fo_write_narrow", "fo_write_narrow"),
            ("hshare_scalars", "hshare_scalars"), ("hshare_head", "hshare_head"), ("recon_err", "recon_err")]
    W = None
else:
    rows = [("H", "H"), ("dH", "dH"), ("kl", "kl"), ("dH/kl", None), ("fo", "fo"), ("half_curv", None),
            ("dH_pg", "dH_pg"), ("dH_adam", "dH_adam"), ("dH_mom", "dH_mom"), ("cos_d_g", "cos_d_g"),
            ("cos_d_adam", "cos_d_adam"), ("cos_d_mom", "cos_d_mom"), ("lag1_cos_d", "lag1_cos_d"),
            ("lag1_cos_g", "lag1_cos_g"), ("lag1_cos_gperp", "lag1_cos_gperp"), ("cos_g_h", "cos_g_h"),
            ("pg_up", None), ("upd_up", None), ("dims_up", "dims_up"), ("x_t*x_t+1", None), ("acf1_x", None),
            ("fo_gain", "fo_gain"), ("fo_head", "fo_head"), ("fo_trunk", "fo_trunk"),
            ("lag1_cos_d_gain", "lag1_cos_d_gain"), ("lag1_cos_d_head", "lag1_cos_d_head"),
            ("lag1_cos_d_trunk", "lag1_cos_d_trunk"), ("lag1_cos_g_gain", "lag1_cos_g_gain"), ("lr", "lr")]

ub = np.unique(bins)
print("bin(M)".ljust(20) + "".join(f"{b * width / 1e6:>9.1f}" for b in ub))
for name, key in rows:
    vals = []
    for b in ub:
        m = bins == b
        if key is not None:
            if key not in z:
                vals.append(np.nan)
                continue
            vals.append(np.nanmean(col(key)[m]))
        elif name == "half_curv":
            vals.append(0.5 * np.nanmean(col("curv_write" if kind == "writer" else "curv")[m]))
        elif name == "dH/kl":
            vals.append(np.nanmean(col("dH")[m]) / np.nanmean(col("kl")[m]))
        elif name == "pg_up":
            vals.append(np.nanmean(col("dH_pg")[m] > 0))
        elif name in ("write_up", "upd_up"):
            vals.append(np.nanmean(col("dH_write" if kind == "writer" else "dH")[m] > 0))
        elif name == "x_t*x_t+1":
            if kind == "writer":
                x0, x1 = col("prev_g_along_prev_h")[m], col("g_along_prev_h")[m]
            else:
                x0, x1 = col("prev_g_along_prev_h_rel")[m], col("g_along_prev_h_rel")[m]
            vals.append(np.nanmean(np.sign(x0) * np.sign(x1)))
        elif name == "acf1_x":
            vals.append(lagcorr(col("cos_g_h")[m]))
    print(name.ljust(20) + "".join(f"{v:>9.3g}" for v in vals))
if kind == "writer":
    tot = {k: np.nansum(col(k)) / col(k).shape[1] for k in ("dH_write", "fo_W", "fo_G", "fo_perp")}
    tot["half_curv"] = 0.5 * np.nansum(col("curv_write")) / col("curv_write").shape[1]
    print("lifetime sums per agent:", {k: round(float(v), 3) for k, v in tot.items()})
