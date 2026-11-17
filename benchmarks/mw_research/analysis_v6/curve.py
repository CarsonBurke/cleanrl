import numpy as np, torch
log = torch.load("benchmarks/mw_research/analysis_v6/probe_out/probe_log.pt", weights_only=False)
grid = torch.logspace(-7, 0, 15).numpy()
print("scales", " ".join(f"{g:.1e}" for g in grid))
for k, it in ((3, 119), (2, 122), (1, 246), (0, 222), (2, 100), (0, 100)):
    a = log[it - 1]["agents"][k]; assert log[it-1]["iteration"] == it
    print(f"a{k} it{it} kl64", " ".join(f"{v:.1e}" for v in a["curve64"]))
    print(f"a{k} it{it} kl32", " ".join(f"{v:.1e}" for v in a["curve32"]))
    print(f"   KL/s^2 (64)", " ".join(f"{v/g**2:.1e}" for v, g in zip(a["curve64"], grid)))
    print("   log_gain step", np.round(a["applied_log_gain_step"], 5), "dW lg", np.round(a["dW_scalars"][:12], 2),
          "\n   dG lg", np.round(a["dG_scalars"][:12], 2), "g lg", np.round(a["g_scalars"][:12], 1))
    print("   rms dW/dG:", {n: (round(a[f"dW_rms_{n}"], 4), round(a[f"dG_rms_{n}"], 4), round(a[f"g_share_{n}"], 4)) for n in ("narrow", "wide_trunk", "head", "log_gain", "bias")})
