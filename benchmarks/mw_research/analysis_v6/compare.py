import sys; sys.path.insert(0, "scripts")
from pathlib import Path
import numpy as np, _runs
def mr(prefix, suf):
    d = sorted(Path("runs").glob(f"HalfCheetah-v4__{prefix}{suf}__1__*"))[-1]
    s, v = _runs.load_scalars(d, {"charts/mean_reward"})["charts/mean_reward"]
    return dict(zip(s.tolist(), v.tolist()))
for suf in ("", "_a1", "_a2", "_a3"):
    o, p = mr("mw_writer_v6_gradgae_n0", suf), mr(sys.argv[1], suf)
    common = sorted(set(o) & set(p))
    diff = [s for s in common if abs(o[s] - p[s]) > 1e-6]
    print(suf or "_a0", "common", len(common), "first diff step", diff[0] if diff else None,
          "probe last", max(p), "probe final mr", round(p[max(p)]*1000))
o, p = mr("mw_writer_v6_gradgae_n0", ""), mr(sys.argv[1], "")
for s in sorted(o)[:12]:
    print(s, o[s], p[s])
