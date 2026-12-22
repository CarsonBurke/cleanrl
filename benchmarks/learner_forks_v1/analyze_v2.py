"""Summarize learner_forks_v1 fork results: per checkpoint, rank agreement, critic channel, oracle gain.

J_h(c, s): mean deterministic return over the 32-seed bank, h post-fork iterations, candidate c,
post-fork stream s. One-step dJ1(c) = J_0(c) - J_0(null) (stream-independent). Long-horizon
dJ_h(c) = mean_s J_h(c, s) - J_ck. Fork noise sigma_h is the pooled within-candidate SD across
streams (every candidate, same checkpoint); the SE of a candidate-minus-u0 difference uses the
paired (common-stream) differences when >= 2 streams exist.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ACTOR_DIFF = ("u0", "u0x0.5", "u0x2", "actor_rand0", "actor_rand1", "actor_rand2", "actor_rand3", "null")
CRITIC = ("critic_zero", "critic_x2", "critic_rand", "critic_mc", "critic_2xepochs")


def load(directory):
    cells = defaultdict(dict)
    for f in sorted(Path(directory).glob("ck*_s*.json")):
        r = json.loads(f.read_text())
        cells[r["global_step"]][r["stream"]] = r
    return cells


def main(directory=HERE / "results_v2"):
    lines = []
    out = lines.append
    for step, streams in sorted(load(directory).items()):
        ss = sorted(streams)
        first = streams[ss[0]]
        names = [n for n in first["candidates"] if all(n in streams[s]["candidates"] for s in ss)]
        horizons = [str(h) for h in first["horizons"]]
        fps = {tuple(streams[s]["u0_fingerprint"]) for s in ss}
        J = {n: {h: np.array([np.mean(streams[s]["candidates"][n]["J"][h]) for s in ss])
                 for h in ["0"] + horizons if all(h in streams[s]["candidates"][n]["J"] for s in ss)}
             for n in names}
        base = np.mean(J["null"]["0"])
        out(f"\n## checkpoint {step} (iteration {first['iteration']}, J_ck={first['J_ck_mean']:.0f}, "
            f"streams={ss}, u0 identical across streams: {len(fps) == 1})")
        out(f"KL(u0)={first['kl_u0']:.4f}  rms dV(u0)={first['dv_u0']:.4f}")
        for n in names:
            det = first["candidates"][n].get("determinism_maxdiff")
            if det:
                out(f"determinism (u0, stream 0) max |param - base run|: {det}")
        hdr = "| candidate | KL | rmsdV | dJ1 | " + " | ".join(f"dJ@{h} (mean±sd)" for h in horizons) + " |"
        out(hdr)
        out("|" + "---|" * (4 + len(horizons)))
        for n in names:
            inf = first["candidates"][n]
            cells = [f"{np.mean(J[n]['0']) - base:+.0f}"]
            for h in horizons:
                if h in J[n]:
                    v = J[n][h] - base
                    cells.append(f"{v.mean():+.0f} ± {v.std(ddof=1) if len(v) > 1 else float('nan'):.0f}")
                else:
                    cells.append("-")
            out(f"| {n} | {inf['kl_from_z0']:.4f} | {inf['dv_rms_from_z0']:.3f} | " + " | ".join(cells) + " |")
        for h in horizons:
            have = [n for n in names if h in J[n]]
            if len(have) < 3:
                continue
            within = np.array([J[n][h].var(ddof=1) for n in have]) if len(ss) > 1 else None
            sigma = float(np.sqrt(within.mean())) if within is not None else float("nan")
            m = {n: J[n][h].mean() for n in have}
            one = {n: np.mean(J[n]["0"]) for n in have}
            rho_all = spearmanr([one[n] for n in have], [m[n] for n in have]).correlation
            act = [n for n in have if n not in CRITIC]
            rho_act = spearmanr([one[n] for n in act], [m[n] for n in act]).correlation
            # Per-stream Spearman (CRN within a stream), averaged.
            rho_s = np.mean([spearmanr([one[n] for n in act], [J[n][h][k] for n in act]).correlation
                             for k in range(len(ss))])
            out(f"\n### h={h} iterations ({int(h) * 16384 / 1e6:.2f}M steps)")
            out(f"fork noise SD (single fork, pooled within-candidate): {sigma:.0f};  "
                f"SE of a {len(ss)}-stream mean: {sigma / np.sqrt(len(ss)):.0f}")
            out(f"Spearman(dJ1, dJ@h): all {len(have)} candidates {rho_all:+.2f}; actor-differing "
                f"{len(act)} {rho_act:+.2f}; per-stream mean (actor-differing) {rho_s:+.2f}")
            u = J["u0"][h]
            for n in have:
                if n == "u0":
                    continue
                d = J[n][h] - u
                se_paired = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                se_unpaired = sigma * np.sqrt(2 / len(ss))
                flag = " **>2SE**" if d.mean() > 2 * max(se_paired, se_unpaired) else (
                    " (<-2SE)" if d.mean() < -2 * max(se_paired, se_unpaired) else "")
                out(f"  {n:12s} - u0 = {d.mean():+6.0f}  (paired SE {se_paired:4.0f}, unpaired SE {se_unpaired:4.0f}){flag}")
            crit = [n for n in have if n in CRITIC]
            if crit:
                eff = np.array([abs(J[n][h].mean() - u.mean()) for n in crit])
                out(f"critic-only |effect| vs u0: mean {eff.mean():.0f}, max {eff.max():.0f}; "
                    f"in units of unpaired SE: {eff.mean() / (sigma * np.sqrt(2 / len(ss))):.2f}")
    text = "\n".join(lines)
    print(text)
    return text


if __name__ == "__main__":
    main(*sys.argv[1:])
