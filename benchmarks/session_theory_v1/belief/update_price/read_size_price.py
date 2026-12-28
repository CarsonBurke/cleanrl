"""How many directions of a real life's row matrix must a critic read before the loss bound says anything?

Bound (Astra): dropping all but the top k directions costs information
D_k = m/2 sum_{i>k} [log(1+l_i) - l_i/(1+l_i)], and at most n_left * R * sqrt(2 D_k) of pay (R = pay range a turn).
Features: birth WorthNet trunk (256), as in new_ground_onset_audit.py. m = 18 (17 place changes and pay).
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
from cleanrl.one_life_neural_v5_lives import WorthNet

LEAD, DEV, M = "/var/tmp/oab/lead", "cuda", 18
torch.manual_seed(1)
net = WorthNet(17, 6, 256).to(DEV).eval()
for name in sys.argv[1:]:
    row = torch.load(f"{LEAD}/{name}/life_rows.pt", map_location="cpu", weights_only=False)
    S, A = (row[k].reshape(-1, row[k].shape[-1]).float() for k in (("S", "A") if "S" in row else ("s", "a")))
    mu, sd = S[:70].mean(0), S[:70].std(0).clamp_min(.05)
    G, last = torch.zeros(256, 256, dtype=torch.float64, device=DEV), 0
    for n in (70, 1000, 5000, 20000, len(S)):
        with torch.no_grad():
            for i in range(last, n, 8192):
                j = min(n, i + 8192)
                f = net.net[:-1](torch.cat([((S[i:j] - mu) / sd).clamp(-10, 10), A[i:j]], -1).to(DEV)).double() / 16
                G += f.T @ f
        last = n
        lam = torch.linalg.eigvalsh(G).flip(0).clamp_min(0)
        out = []
        for ridge in (1., .01):
            l = lam / ridge
            D = M / 2 * (torch.log1p(l) - l / (1 + l))
            tail = torch.cat([D.flip(0).cumsum(0).flip(0), D.new_zeros(1)])
            out.append(f"ridge {ridge:g}: total {tail[0]:7.1f} nats, k for D<1/2: {int((tail < .5).int().argmax()):3d}, for loss<10%: {int((tail < .005).int().argmax()):3d}")
        print(f"{name[9:32]:24s} turns {n:6d} | " + " | ".join(out))
