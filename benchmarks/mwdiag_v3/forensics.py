"""Per-iteration forensics of a meta-writer population run: per-agent mean_reward vs population meta metrics."""
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import _runs  # noqa: E402
import numpy as np  # noqa: E402

base = sys.argv[1]  # e.g. runs/HalfCheetah-v4__meta_writer_v3__1__1793759365
lo, hi = (float(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1e12)
env, name, seed, stamp = Path(base).name.split("__")
dirs = [Path(base)] + sorted(Path("runs").glob(f"{env}__{name}_a*__{seed}__{stamp}"), key=lambda p: int(p.name.split("_a")[-1].split("__")[0]))
agents = [_runs.load_scalars(d, {"charts/mean_reward"})["charts/mean_reward"] for d in dirs]
meta = _runs.load_scalars(dirs[0])
cols = ["meta/grad_norm", "meta/grad_norm_row_optimizer", "meta/grad_norm_local_rules", "meta/grad_norm_credit",
        "meta/grad_norm_reader", "meta/recompute_logp_error", "meta/outer_loss", "policy/concentration",
        "critic/explained_variance", "meta/wide_log_step", "meta/wide_log_sigma", "meta/wide_angle",
        "meta/narrow_log_step", "meta/narrow_log_sigma", "meta/narrow_angle", "meta/scalars_log_step",
        "meta/scalars_angle", "meta/momentum", "meta/credit_residual"]
cols = [c for c in (sys.argv[4].split(",") if len(sys.argv) > 4 else cols) if c in meta]
steps = agents[0][0]
print("step  " + " ".join(f"a{k}" .rjust(6) for k in range(len(agents))) + " " + " ".join(c.split("/")[-1][:11].rjust(11) for c in cols))
for i, s in enumerate(steps):
    if not lo <= s <= hi:
        continue
    row = [f"{a[1][np.searchsorted(a[0], s)]:6.2f}" if np.searchsorted(a[0], s) < len(a[0]) else "   nan" for a in agents]
    m = []
    for c in cols:
        st, v = meta[c]
        j = np.searchsorted(st, s)
        m.append(f"{v[j]:11.4g}" if j < len(st) and st[j] == s else " " * 11)
    print(f"{s/1e6:5.3f} " + " ".join(row) + " " + " ".join(m))
