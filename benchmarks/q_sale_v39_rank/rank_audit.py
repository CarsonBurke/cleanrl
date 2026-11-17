"""Rank / collapse audit of SALE embeddings (zs, zsa, critic features) across checkpoints.

For each checkpoint, samples rows of training_history (critic-normalized obs, actions)
and reports, per representation: entropy effective rank, participation ratio, number of
singular directions for 99% of variance, fraction of always-negative units (dead ELU),
and mean |cosine| between random pairs of centered rows. A freshly initialized network
(same classes, PyTorch default init) evaluated on the same rows is the no-training control.
"""
import argparse
import json
import re
from pathlib import Path

import torch

from cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_pooled_zs_actor_v26 import Critic, Encoder

import torch.nn.functional as F


def stats(x, gen, dead=True):
    x = x.double()
    xc = x - x.mean(0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    var = s.square()
    p = s / s.sum()
    p = p[p > 0]
    erank = torch.exp(-(p * p.log()).sum()).item()
    pr = (var.sum().square() / var.square().sum()).item()
    k99 = int((torch.cumsum(var, 0) / var.sum() < 0.99).sum().item()) + 1
    n = xc.shape[0]
    i = torch.randint(n, (16384,), generator=gen, device="cpu").to(x.device)
    j = torch.randint(n - 1, (16384,), generator=gen, device="cpu").to(x.device)
    j = j + (j >= i).long()
    cos = F.cosine_similarity(xc[i], xc[j], dim=1).abs().mean().item()
    out = {"dim": x.shape[1], "erank": erank, "pr": pr, "k99": k99, "abs_cos": cos}
    out["dead_frac"] = (x.max(0).values < 0).double().mean().item() if dead else None
    return out


@torch.no_grad()
def representations(enc, critic, obs, act):
    h1 = F.elu(enc.zs1(obs))
    h2 = F.elu(enc.zs2(h1))
    zs3 = enc.zs3(h2)
    zs = (zs3 / zs3.abs().mean(-1, keepdim=True).clamp(min=1e-8))
    zsa = enc.zsa(zs, act)
    feats = critic.features(obs, act, zsa, zs)
    return {"zs_hidden2": (h2, True), "zs3_pre_norm": (zs3, False), "zs": (zs, False),
            "zsa": (zsa, False), "critic_feat_q1": (feats[0], True), "critic_feat_q2": (feats[1], True)}


def load_into(prefix, sd, module):
    module.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--rows", type=int, default=16384)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    results = {}
    for run in a.runs:
        run = Path(run)
        ckpts = sorted(run.glob("checkpoint_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
        rr = {}
        for ck in ckpts:
            step = int(re.findall(r"\d+", ck.stem)[0])
            c = torch.load(ck, map_location="cpu", weights_only=False)
            sd, hist = c["agent"], c["training_history"]
            obs_all = hist["observations"].reshape(-1, hist["observations"].shape[-1])
            act_all = hist["actions"].reshape(-1, hist["actions"].shape[-1])
            gen = torch.Generator().manual_seed(1)
            idx = torch.randperm(obs_all.shape[0], generator=gen)[: a.rows]
            obs, act = obs_all[idx].to(dev).float(), act_all[idx].to(dev).float()
            sdim, adim = obs.shape[1], act.shape[1]
            zs_dim = sd["encoder.zs3.weight"].shape[0]
            hdim = sd["encoder.zs1.weight"].shape[0]
            critic = load_into("critic.", sd, Critic(sdim, adim, zs_dim, hdim)).to(dev).eval()
            row = {"obs": stats(obs, gen, dead=False)}
            for name in ("encoder", "fixed_encoder", "actor_encoder"):
                if f"{name}.zs1.weight" not in sd:
                    continue
                enc = load_into(name + ".", sd, Encoder(sdim, adim, zs_dim, hdim)).to(dev).eval()
                for rep, (x, dead) in representations(enc, critic, obs, act).items():
                    if name != "fixed_encoder" and rep.startswith("critic"):
                        continue  # critic is trained against fixed_encoder's zs/zsa
                    row[f"{name}/{rep}"] = stats(x, gen, dead)
            torch.manual_seed(1)
            r_enc = Encoder(sdim, adim, zs_dim, hdim).to(dev).eval()
            r_crit = Critic(sdim, adim, zs_dim, hdim).to(dev).eval()
            for rep, (x, dead) in representations(r_enc, r_crit, obs, act).items():
                row[f"random_init/{rep}"] = stats(x, gen, dead)
            rr[step] = row
            print(run.name, step, {k: round(v["erank"], 1) for k, v in row.items()}, flush=True)
            del c
        results[run.name] = rr
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
