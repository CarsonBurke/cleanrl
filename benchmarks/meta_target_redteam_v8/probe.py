"""Red-team probe of meta_target v8: runs v8's own main() unchanged, and on split 0 of every PROBE_EVERY-th rollout
decomposes the exact first-order meta-gradient on the credit's global log-scale, d L / d s = <y, dL/dy>, into the
credit's common mode, its advantage-regressed part and the remainder, and scans the held-out objective over the scale
(also in-sample on the train split, and with the student lr x0.25). Writes JSON lines to $PROBE_OUT.
Usage: probe.py <v8 args...>  (env PROBE_OUT, PROBE_EVERY)."""
import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
import cleanrl.meta_target.ppo_continuous_action_meta_target_v8 as m  # noqa: E402

OUT = open(os.environ.get("PROBE_OUT", "benchmarks/meta_target_redteam_v8/probe.jsonl"), "w")
EVERY = int(os.environ.get("PROBE_EVERY", "4"))
LOG_SCALES = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
orig_distil, orig_surrogate, orig_forward = m.distil, m.surrogate, m.MetaTarget.forward
state = {"iteration": 0, "split": 0, "stash": None, "data": None}


def forward(self, data, memory, progress, evidence_odd_fraction=False):
    state["data"] = data
    return orig_forward(self, data, memory, progress, evidence_odd_fraction)


def distil(actor, optimizer, params, obs, native, old_logp, credit, epochs, create_graph=True):
    if create_graph:
        state["stash"] = (actor, optimizer, {k: v.detach() for k, v in params.items()}, obs, native, old_logp,
                          credit.detach(), epochs)
    else:
        state["iteration"] += 1
        state["split"] = 0
    return orig_distil(actor, optimizer, params, obs, native, old_logp, credit, epochs, create_graph)


def heldout(actor, params, h, clip):
    with torch.no_grad():
        unclipped, alpha, beta = orig_surrogate(actor, params, *h, None)
        clipped, _, _ = orig_surrogate(actor, params, *h, clip)
    return unclipped.item(), clipped.item()


def probe(actor, opt, start, obs, native, old_native, credit, epochs, h, clip):
    data = state["data"]
    # train env indices, recovered by matching the first step's actions
    first = data["native"][0]
    train_idx = torch.stack([(first == native[0, j]).all(-1).nonzero()[0, 0] for j in range(native.shape[1])])
    adv_tr = data["advantages"][:, train_idx]
    old_logp_tr = (old_native - data["dim_logp"].new_tensor(0)).sum(-1) - h[4].sum()
    t = (obs, native, old_logp_tr, adv_tr, h[4])
    # exact dL/dy on this split (clipped held-out objective, as the meta loop uses)
    y = credit.clone().requires_grad_()
    leaves = {k: v.clone().requires_grad_() for k, v in start.items()}
    trial, _, _ = orig_distil(actor, opt, leaves, obs, native, old_native, y, epochs)
    obj, _, _ = orig_surrogate(actor, trial, *h, clip)
    g, = torch.autograd.grad(obj, y)
    common = credit.mean().expand_as(credit)
    a = adv_tr[..., None].expand_as(credit)
    ac = a - a.mean()
    beta = ((credit - credit.mean()) * ac).sum() / ac.square().sum()
    aligned = beta * ac
    rest = credit - common - aligned
    row = {"iter": state["iteration"], "dLds": (credit * g).sum().item(), "dLds_common": (common * g).sum().item(),
           "dLds_aligned": (aligned * g).sum().item(), "dLds_rest": (rest * g).sum().item(),
           "credit_mean": credit.mean().item(), "aligned_beta": beta.item(),
           "rms": {"common": common.square().mean().sqrt().item(), "aligned": aligned.square().mean().sqrt().item(),
                   "rest": rest.square().mean().sqrt().item()},
           "g_cos_adv": torch.nn.functional.cosine_similarity(g.flatten(), a.flatten(), 0).item(),
           "g_mean": g.mean().item(), "g_rms": g.square().mean().sqrt().item()}
    scans = {}
    lr = opt.lr
    for name, c in (("full", credit), ("common", common), ("aligned", aligned), ("nocommon", credit - common),
                    ("full_lr025", credit)):
        opt.lr = lr * (0.25 if name.endswith("lr025") else 1.0)
        curve = []
        for ls in LOG_SCALES:
            p, losses, _ = orig_distil(actor, opt, dict(start), obs, native, old_native, c * float(torch.e) ** ls,
                                       epochs, create_graph=False)
            p = {k: v.detach() for k, v in p.items()}
            hu, hc = heldout(actor, p, h, clip)
            tu, _ = heldout(actor, p, t, clip)
            with torch.no_grad():
                a1, b1 = m.beta_parameters(m.functional_call(actor, p, (h[0],)))
                a0, b0 = m.beta_parameters(m.functional_call(actor, start, (h[0],)))
                kl = m.beta_kl(a0, b0, a1, b1).sum(-1).mean().item()
            curve.append({"ls": ls, "held_unclip": hu, "held_clip": hc, "train_unclip": tu, "kl": kl,
                          "distil_red_frac": ((losses[0] - losses[-1]) / losses[0]).item()})
        scans[name] = curve
    opt.lr = lr
    row["scans"] = scans
    OUT.write(json.dumps(row) + "\n")
    OUT.flush()


def surrogate(actor, params, obs, native, old_logp, adv, log_action_scale, clip=None):
    if state["split"] == 0 and state["iteration"] % EVERY == 0 and state["stash"] is not None:
        actor_, opt, start, o, n, on, c, ep = state["stash"]
        probe(actor_, opt, start, o, n, on, c, ep, (obs, native, old_logp, adv, log_action_scale), clip)
    state["split"] += 1
    return orig_surrogate(actor, params, obs, native, old_logp, adv, log_action_scale, clip)


m.distil, m.surrogate, m.MetaTarget.forward = distil, surrogate, forward
sys.argv = [m.__file__] + sys.argv[1:]
m.main()
