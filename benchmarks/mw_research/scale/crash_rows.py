"""Which wide rows of which agent turn nonfinite in sample(), and their gamma draws / kappa / mean row."""
import sys
import torch
dump = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
w = dump["weights"]["first_down"]  # (N, 43, 64) = wide rows 0..42 of each env
bad = ~torch.isfinite(w)
envs, rows = bad.any(2).nonzero(as_tuple=True)
print("bad (env,row) pairs", list(zip(envs.tolist(), rows.tolist()))[:20])
agent, row = int(envs[0]) // 16, int(rows[0])
s, n = dump["state"], dump["noise"]
print("agent", agent, "row", row, "log_kappa", s["log_kappa"][agent, 86 + row].item())
print("mean row finite", torch.isfinite(s["wide"][agent, row]).all().item(), "norm", s["wide"][agent, row].norm().item())
g = n["wide_gamma"][agent, :, row]; a = n["wide_alpha"][agent, :, row]
print("gamma draws (G_kappa, G_0) per env", g.tolist()[:4], "alpha", a[:2].tolist())
print("min G_kappa over all", n["wide_gamma"][..., 0].min().item(), "max", n["wide_gamma"][..., 0].max().item())
print("noise row finite", torch.isfinite(n["wide"][agent, :, row]).all().item())
mu = s["wide"][agent, row]; eps = n["wide"][agent, 0, row]
t = eps - mu * (mu * eps).sum()
print("tangent norm", t.norm().item())
