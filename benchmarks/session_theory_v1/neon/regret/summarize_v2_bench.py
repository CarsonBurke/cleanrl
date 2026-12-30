"""Parse mlq logs and compute exact per-life Bayes-weighted tables (word, reply, total, 1k/3k/10k/30k, us/row)."""
import math
import re
import subprocess
import numpy as np

LN2 = math.log(2.0)


def get_log(jid: int) -> str:
    return subprocess.check_output(["mlq", "logs", str(jid)], text=True, stderr=subprocess.DEVNULL)


def bayes_mix_lives(lives_list):
    """Exact per-life Bayes mixture: -log2(mean_k(2^{-b_k(l)})) for each life l."""
    arr = np.asarray(lives_list, dtype=np.float64)  # (K, L)
    # -log2((1/K) sum_k 2^{-arr_k}) = min_k arr_k - log2((1/K) sum_k 2^{-(arr_k - min_k)})
    mn = arr.min(axis=0)
    return mn - np.log2(np.mean(2.0 ** (-(arr - mn[None, :])), axis=0))


def parse_v6(jids):
    """Returns dict[(body, D, seed)] -> dict(us, w, nw, m1k, m3k, m10k, m30k, lives, diag)."""
    out = {}
    rx = re.compile(
        r"\[v6_diag stream_(\w+)_s(\d+)\.bin D=(\d+) W=\d+ M=\d+ N=\d+\]\s+([\d.]+) us/row \(w=([\d.-]+) nw=([\d.-]+)\) \|"
        r"\s+1k:([\d.-]+)/([\d.-]+)/([\d.-]+)\s+3k:([\d.-]+)/([\d.-]+)/([\d.-]+)\s+10k:([\d.-]+)/([\d.-]+)/([\d.-]+)\s+30k:([\d.-]+)/([\d.-]+)/([\d.-]+)"
        r"\s+\| lives:\s+([^\n]+)"
    )
    for jid in jids:
        txt = get_log(jid)
        for m in rx.finditer(txt):
            body, s, D = m.group(1), int(m.group(2)), int(m.group(3))
            lives = [float(x) for x in m.group(19).strip().split()]
            out[(body, D, s)] = {
                "us": float(m.group(4)), "w": float(m.group(5)), "nw": float(m.group(6)),
                "m1k": float(m.group(7)), "m3k": float(m.group(10)),
                "m10k": float(m.group(13)), "m30k": float(m.group(16)),
                "lives": lives,
            }
    return out


def parse_bayes_nn(jids):
    """Returns dict[(rival, body, seed)] -> dict(us, w, nw, m1k, m3k, m10k, m30k, lives, diag)."""
    out = {}
    rx = re.compile(
        r"\[BAYES-(\w+)\s+(\w+)\s+s=(\d+)\s+K=\d+x8\]\s+[\d.]+s\s+\(\s*([\d.]+) us/r,\s+([^)]+)\) \|"
        r"\s+1k:([\d.-]+)/([\d.-]+)/([\d.-]+)\s+3k:([\d.-]+)/([\d.-]+)/([\d.-]+)\s+10k:([\d.-]+)/([\d.-]+)/([\d.-]+)\s+30k:([\d.-]+)/([\d.-]+)/([\d.-]+)"
        r"\s+\| wP:[^|]+\| lives:\s+([^\n]+)"
    )
    for jid in jids:
        try:
            txt = get_log(jid)
        except Exception:
            continue
        for m in rx.finditer(txt):
            rival, body, s = m.group(1), m.group(2), int(m.group(3))
            nw_info = m.group(5)
            wm = re.search(r"w=([\d.-]+)\s+nw=([\d.-]+)", nw_info)
            w_val = float(wm.group(1)) if wm else float("nan")
            nw_val = float(wm.group(2)) if wm else float("nan")
            lives = [float(x) for x in m.group(18).strip().split()]
            out[(rival, body, s)] = {
                "us": float(m.group(4)), "w": w_val, "nw": nw_val, "nw_info": nw_info,
                "m1k": float(m.group(6)), "m3k": float(m.group(9)),
                "m10k": float(m.group(12)), "m30k": float(m.group(15)),
                "lives": lives,
            }
    return out


def agg_lives(entries):
    lives = []
    for e in entries:
        lives.extend(e["lives"])
    a = np.array(lives)
    return {
        "n": len(a), "mean": a.mean(), "med": np.median(a), "max": a.max(),
        "us": np.mean([e["us"] for e in entries]),
        "w": np.mean([e["w"] for e in entries]),
        "nw": np.mean([e["nw"] for e in entries]),
        "m1k": np.mean([e["m1k"] for e in entries]),
        "m3k": np.mean([e["m3k"] for e in entries]),
        "m10k": np.mean([e["m10k"] for e in entries]),
        "lives": a,
    }


if __name__ == "__main__":
    v6_jids = [52335, 52336, 52337, 52338, 52339, 52340, 52341, 52342, 52343, 52344, 52345, 52346, 52347, 52348, 52377, 52378, 52381, 52382]
    nn_jids = [
        52349, 52350, 52351, 52352, 52353, 52354, 52355, 52356, 52357, 52358, 52359, 52360,
        52361, 52364, 52383, 52384, 52385, 52386, 52387, 52388, 52389, 52390, 52391,
        52392, 52395, 52398, 52401, 52404, 52407,
        52435, 52437, 52439, 52441, 52443, 52445, 52447, 52449, 52451,
        52453, 52455, 52456, 52457, 52458, 52459, 52460, 52461, 52462,
    ]
    v6 = parse_v6(v6_jids)
    nn = parse_bayes_nn(nn_jids)

    for body in ("384", "swap", "leaky", "hybrid", "wide8", "blind1", "blind2"):
        print(f"\n=== {body.upper()} ===")
        # v6 individual D and Bayes over D={2,4,8}
        d_entries = {}
        for D in (2, 4, 8):
            es = [v6[(body, D, s)] for s in (1, 2, 3) if (body, D, s) in v6]
            if es:
                ag = agg_lives(es)
                d_entries[D] = (es, ag)
                print(
                    f"  v6 D={D} (n={ag['n']:2d}): 30k={ag['mean']:7.1f} (med={ag['med']:7.1f}, max={ag['max']:7.1f}) | "
                    f"w={ag['w']:7.1f} nw={ag['nw']:5.1f} | 1k:{ag['m1k']:5.1f} 3k:{ag['m3k']:6.1f} 10k:{ag['m10k']:6.1f} | {ag['us']:6.0f} us/r"
                )
        if 2 in d_entries and 4 in d_entries and 8 in d_entries:
            # Match lengths per seed (36 lives for 384/swap/leaky/hybrid; 9 lives for wide8 D=8!)
            l2, l4, l8 = [], [], []
            for s in (1, 2, 3):
                if (body, 2, s) in v6 and (body, 4, s) in v6 and (body, 8, s) in v6:
                    k = min(len(v6[(body, 2, s)]["lives"]), len(v6[(body, 4, s)]["lives"]), len(v6[(body, 8, s)]["lives"]))
                    l2.extend(v6[(body, 2, s)]["lives"][:k])
                    l4.extend(v6[(body, 4, s)]["lives"][:k])
                    l8.extend(v6[(body, 8, s)]["lives"][:k])
            bm = bayes_mix_lives([l2, l4, l8])
            print(f"  v6 BAYES(D=2,4,8) (n={len(bm):2d}): 30k={bm.mean():7.1f} (med={np.median(bm):7.1f}, max={bm.max():7.1f})")
        for rival in ("lstm", "gru", "tf"):
            es = [nn[(rival, body, s)] for s in (1, 2, 3) if (rival, body, s) in nn]
            if es:
                ag = agg_lives(es)
                nw_s = f"w={ag['w']:7.1f} nw={ag['nw']:5.1f}" if not math.isnan(ag["w"]) else es[0]["nw_info"]
                print(
                    f"  BAYES-{rival:4s} (n={ag['n']:2d}): 30k={ag['mean']:7.1f} (med={ag['med']:7.1f}, max={ag['max']:7.1f}) | "
                    f"{nw_s} | 1k:{ag['m1k']:5.1f} 3k:{ag['m3k']:6.1f} 10k:{ag['m10k']:6.1f} | {ag['us']:6.0f} us/r"
                )
