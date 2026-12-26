"""Where lived_apart's life pay comes from, and what its wants are late. Pairs as in lived_wants_scores.py. Pay in millions over the life by who lived: the pay
self | drawn wants. Late wants: the mean want of the drawn stretches of the last 100k acts (bare ones, unit length, critic's units), its cosine with the single
ones (least), and its largest parts. Broken episodes per 100k acts."""
import glob
import json

import numpy as np

N = ["height", "pitch", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot", "vx", "vz", "vpitch", "v_bth", "v_bsh", "v_bfo", "v_fth", "v_fsh", "v_ffo"]
read = lambda name, file: [json.loads(line) for line in open(glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_{name}__1__*")[0] + f"/{file}.jsonl")]
for pair in (("v5_apart_fine_1", "v6_lived_fine_14"), ("v5_apart_fine_2", "v6_lived_fine_15"), ("v5_apart_fine_3", "v6_lived_fine_16"), ("v6_drawn_fine_21", "v6_lived_fine_21"),
             ("v6_drawn_fine_22", "v6_lived_fine_22"), ("v5_apart_1", "v6_lived_11"), ("v5_apart_2", "v6_lived_12"), ("v5_apart_3", "v6_lived_13")):
    for name in pair:
        s, e = read(name, "stretches"), read(name, "episodes")
        own, drawn = (sum(x["pay"] for x in s if (x["ray"] == -1) == p) / 1e6 for p in (True, False))
        text = f"{name:18} {own:5.2f} | {drawn:5.2f}  broken per 100k " + " ".join(str(sum(x["broke"] for x in e if end - 1e5 < x["step"] <= end)) for end in range(100000, 500001, 100000))
        if "lived" in name:
            for lo, hi in ((25000, 100000), (400000, 500001)):
                w = np.array([x["want"][1:] for x in s if x["ray"] is None and x["want"][0] == 0 and lo < x["step"] <= hi])
                mean = w.mean(0) / np.linalg.norm(w.mean(0))
                top = np.argsort(-np.abs(mean))[:4]
                text += f" | wants {lo // 1000}-{hi // 1000}k: least cosine with their mean {(w @ mean).min():.3f}, " + ", ".join(f"{N[j]} {mean[j]:+.2f}" for j in top)
        print(text, flush=True)
