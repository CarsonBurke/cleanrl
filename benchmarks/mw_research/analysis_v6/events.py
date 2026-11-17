import numpy as np, torch
log = torch.load("benchmarks/mw_research/analysis_v6/probe_out/probe_log.pt", weights_only=False)
print("iterations", len(log), log[-1]["iteration"])
for k in range(4):
    first = None
    for r in log:
        a = r["agents"].get(k, {})
        w = a.get("written_kl64", np.nan)
        if "written_kl32" in a and (a["written_kl32"] > 0.1 or not np.isfinite(a["written_kl32"]) or w > 0.1):
            print(f"agent {k} it {r['iteration']} step {r['step']/1e6:.4f} full32 {a['full_kl32']:.3g} full64 {a['full_kl64']:.3g} "
                  f"s1 {a['first_scale']:.3g} landed32 {a['landed32']:.3g} landed64 {a['landed64']:.3g} scale {a['scale']:.3g} "
                  f"written32 {a['written_kl32']:.3g} written64 {w:.3g} conc {a['conc_mean']:.3g} reward {a['raw_reward']*1000:.0f}")
            first = first or r["iteration"]
            if r["iteration"] > first + 3: break
