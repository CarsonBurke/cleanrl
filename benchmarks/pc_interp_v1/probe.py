"""What does the pc_v1 critic know about the actor, and is it true in MuJoCo?

usage: probe.py SNAPSHOT.pt ...   (writes results/<snapshot>.json)

Notation: du = local pre-activation perturbations of all 134 perceptrons, shift(du) = resulting change of the output
pre-activation u3 through the real actor. The "composed" critic Qc(du) = Q(0, 0, shift(du)) uses only the critic's
output-layer credit and the real actor, so its hidden gradient is exact finite-noise backprop.
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch
from torch.func import grad, hessian, vmap

from cleanrl.perceptron_critic import ppo_continuous_action_perceptron_critic_v1 as pc
from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime

configure_runtime(cudnn_deterministic=False, matmul_precision="highest", allow_tf32=False)
MODEL = gym.make("HalfCheetah-v4").unwrapped.model
GAMMA, H = 0.99, 64
L1, L2, L3 = slice(0, H), slice(H, 2 * H), slice(2 * H, 2 * H + 6)
HID = slice(0, 2 * H)
engines = {}


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))


def cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))


def aug(h):
    return torch.cat([h, torch.ones_like(h[..., :1])], -1)


def rollout(raw0, W_first, W_after, switch, frame, horizon):
    """Discounted return from raw0 under W_first for `switch` steps, then W_after. W entries are (N or 1, out, in)."""
    n = len(raw0)
    if n not in engines:
        engines.clear()
        engines[n] = HalfCheetahVector(MODEL, n, torch.float64)
    e = engines[n]
    e.state.zero_()
    e.state[:, 1:18] = raw0.double()
    e.ages.zero_()
    mean, std = frame
    obs, total = raw0.clone(), torch.zeros(n, device="cuda", dtype=torch.float64)
    for t in range(horizon):
        W = W_first if t < switch else W_after
        h = ((obs - mean) / std).clamp(-10, 10)
        for l in range(3):
            w = W[l]
            h = aug(h)
            h = h @ w[0].T if len(w) == 1 else torch.bmm(w, h[:, :, None])[:, :, 0]
            h = torch.tanh(h)
        o, r, _, _ = e.step(h.contiguous())
        obs = o.clone()
        total += GAMMA**t * r
    return total


def probe(path):
    torch.manual_seed(1)
    s = torch.load(path, map_location="cuda", weights_only=False)
    actor = pc.PerceptronActor(17, 6).cuda()
    actor.load_state_dict(s["actor"])
    critic = pc.PerceptronAdvantageCritic(17, 134).cuda()
    critic.load_state_dict(s["critic"])
    for p in (*actor.parameters(), *critic.parameters()):
        p.requires_grad_(False)
    mus, sigma = [m.detach() for m in actor.mus], actor.sigma.detach()
    frame = (s["obs_mean"], s["obs_std"])
    raw_all = s["raw_obs"].float()
    norm = lambda r: ((r - frame[0]) / frame[1]).clamp(-10, 10)  # noqa: E731
    out = {"file": Path(path).name, "step": s["iteration"] * 8192}

    def u3_of(x, du):
        h1 = torch.tanh(aug(x) @ mus[0].T + du[..., L1])
        h2 = torch.tanh(aug(h1) @ mus[1].T + du[..., L2])
        return aug(h2) @ mus[2].T + du[..., L3]

    def composed_du(x, du):
        return torch.cat([torch.zeros_like(du[..., HID]), u3_of(x, du) - u3_of(x, torch.zeros_like(du))], -1)

    def Q(x, du, sc):
        return critic.q_value(x, du, sc)

    def Q1(du, x, sc):
        return critic.q_value(x[None], du[None], sc[None])[0]

    def Qc1(du, x, sc):
        return Q1(composed_du(x, du), x, sc)

    # --- 1. Is hidden credit the chain rule? Gradients at matched noise, not at the mean network.
    M, K = 1024, 8
    pick = torch.randperm(len(raw_all), device="cuda")[:M]
    x = norm(raw_all[pick])
    c = actor.forward_mean_detached(x)
    sc = c["scale_u"]
    xi = torch.randn(K, M, 134, device="cuda")
    xi = torch.cat([xi, -xi])
    g, gc, inside, inside_shuffled = [], [], [], []
    for z in xi:
        du = sc * z
        a, b = vmap(grad(Q1))(du, x, sc), vmap(grad(Qc1))(du, x, sc)
        J = vmap(torch.func.jacrev(lambda d, xx: u3_of(xx, d)))(du, x)[:, :, HID]  # (M, 6, 128)
        basis = torch.linalg.qr(J.transpose(1, 2))[0]
        energy = a[:, HID].square().sum()
        project = lambda B: float((torch.bmm(B.transpose(1, 2), a[:, HID, None]).square().sum() / energy))  # noqa: E731
        inside.append(project(basis))
        inside_shuffled.append(project(basis[torch.randperm(M, device="cuda")]))
        g.append(a), gc.append(b)
    g, gc = torch.stack(g), torch.stack(gc)
    gm, gcm = g.mean(0), gc.mean(0)
    chain1, chain2 = actor.compute_chain_rule_credit(gm[:, L3], *c["h_acts"])
    out["chain"] = {
        "logged_cos_l1_l2": [cos(gm[:, L1], chain1), cos(gm[:, L2], chain2)],
        "cos_smoothed_l1_l2": [cos(gm[:, L], gcm[:, L]) for L in (L1, L2)],
        "cos_state_varying_l1_l2": [cos(gm[:, L] - gm[:, L].mean(0), gcm[:, L] - gcm[:, L].mean(0)) for L in (L1, L2)],
        "cos_state_mean_l1_l2": [cos(gm[:, L].mean(0), gcm[:, L].mean(0)) for L in (L1, L2)],
        "energy_static_l1_l2": [float(M * gm[:, L].mean(0).square().sum() / gm[:, L].square().sum()) for L in (L1, L2)],
        "energy_in_action_span": sum(inside) / len(inside),
        "energy_in_shuffled_span": sum(inside_shuffled) / len(inside_shuffled),
        "chance": 6 / 128,
    }

    w3, w2 = mus[2][:, :-1], mus[1][:, :-1]
    gate1, gate2 = 1 - c["h_acts"][0].square(), 1 - c["h_acts"][1].square()
    other = torch.randperm(M, device="cuda")
    b2 = (gm[:, L3] @ w3) * gate2
    b1 = lambda g2: g2 @ w2  # noqa: E731
    out["gating"] = {
        "l2 cos: own gates, average gates, another state's gates": [cos(gm[:, L2], (gm[:, L3] @ w3) * G) for G in (gate2, gate2.mean(0), gate2[other])],
        "l1 cos: own gates, average gates, another state's gates": [cos(gm[:, L1], b1(b2) * G) for G in (gate1, gate1.mean(0), gate1[other])],
        "l1 cos: chain from the learned g2 instead of g3": cos(gm[:, L1], b1(gm[:, L2]) * gate1),
    }
    perms = [torch.randperm(H, device="cuda") for _ in range(200)]
    null = lambda a, b: float(torch.tensor([cos(a, b[..., q]) for q in perms]).std())  # noqa: E731
    out["gating"]["null std (units permuted) l1, l2"] = [null(gm[:, L1], gcm[:, L1]), null(gm[:, L2], gcm[:, L2])]
    # Input columns of the critic, in normalized-du coordinates: does unit i enter as the action change it causes?
    ms = sc.mean(0)
    into3 = w3 * gate2.mean(0) * ms[L2] / ms[L3][:, None]
    into2 = w2 * gate1.mean(0) * ms[L1] / ms[L2][:, None]
    out["critic_input_weights"] = {}
    for name, w in (("q1", critic.q1.weight[:, 17:]), ("zsu1", critic.zsu1.weight[:, 256:])):
        for tag, a, b in (("l2 vs l3 through mu3", w[:, L2], w[:, L3] @ into3), ("l1 vs l2 through mu2", w[:, L1], w[:, L2] @ into2),
                          ("l1 vs l3 through mu2 mu3", w[:, L1], w[:, L3] @ into3 @ into2)):
            out["critic_input_weights"][f"{name} {tag}: cos, null std"] = [cos(a, b), null(a, b)]

    # --- 2. Same action, different origin: hidden perturbation vs the output perturbation that yields the same action.
    zero = torch.zeros_like(sc)
    q0 = Q(x, zero, sc)
    out["same_action"] = {}
    for name, L in (("l1", L1), ("l2", L2)):
        dq, dq_eq, dq_cancel = [], [], []
        for z in xi:
            du = zero.clone()
            du[:, L] = (sc * z)[:, L]
            eq = composed_du(x, du)
            dq.append(Q(x, du, sc) - q0), dq_eq.append(Q(x, eq, sc) - q0), dq_cancel.append(Q(x, du - eq, sc) - q0)
        dq, dq_eq, dq_cancel = map(torch.stack, (dq, dq_eq, dq_cancel))
        odd = lambda v: v[:K] - v[K:]  # noqa: E731
        out["same_action"][name] = {
            "corr_odd": corr(odd(dq), odd(dq_eq)), "rms_hidden": float(dq.square().mean().sqrt()),
            "rms_equivalent": float(dq_eq.square().mean().sqrt()), "rms_when_action_cancelled": float(dq_cancel.square().mean().sqrt()),
        }

    # --- 3. Curvature: learned Hessian vs the Hessian the chain rule implies.
    n = 128
    with torch.no_grad():
        Hq = torch.cat([vmap(hessian(Q1))(*v) for v in zip(*(t[:n].split(16) for t in (zero, x, sc)))])
        Hc = torch.cat([vmap(hessian(Qc1))(*v) for v in zip(*(t[:n].split(16) for t in (zero, x, sc)))])
    S = sc[:n, :, None] * sc[:n, None, :]
    Hq, Hc = Hq * S, Hc * S
    eye = torch.eye(134, device="cuda", dtype=torch.bool)
    ev = torch.linalg.eigvalsh(Hq.double())
    out["curvature"] = {
        "offdiag_energy": float(Hq[:, ~eye].square().sum() / Hq.square().sum()),
        "cos_offdiag_vs_chain": cos(Hq[:, ~eye], Hc[:, ~eye]), "cos_hidden_block_vs_chain": cos(Hq[:, HID, HID], Hc[:, HID, HID]),
        "participation_rank": float((ev.square().sum(-1) ** 2 / ev.pow(4).sum(-1)).mean()),
        "trace_mean": float(ev.sum(-1).mean()), "positive_energy": float(ev.clamp_min(0).square().sum() / ev.square().sum()),
    }

    # --- 4. Truth: sustained weight draws from visited states, for m steps then the mean policy.
    B, P = 128, 32
    raw0 = raw_all[pick[:B]]
    fan = [18, 65, 65]
    sig = [sigma[L1], sigma[L2], sigma[L3]]
    eps = [torch.randn(P * B, *m.shape, device="cuda") for m in mus]  # independent for every (draw, state)
    dW = [torch.cat([e, -e]) * (sg / d**0.5)[None, :, None] for e, sg, d in zip(eps, sig, fan)]  # (2PB, out, in)
    W = [m + d for m, d in zip(mus, dW)]
    raw_rep = raw0.repeat(2 * P, 1)
    h1u = torch.bmm(W[0], aug(norm(raw_rep))[:, :, None])[:, :, 0]
    h2u = torch.bmm(W[1], aug(torch.tanh(h1u))[:, :, None])[:, :, 0]
    h3u = torch.bmm(W[2], aug(torch.tanh(h2u))[:, :, None])[:, :, 0]
    xx, du, scu, _ = actor.compute_local_perturbations(raw_rep, torch.cat([h1u, h2u, h3u], -1), *frame)
    view = lambda v: v.view(2, P, B)  # noqa: E731
    odd = lambda v: (lambda o: o - o.mean(0))(view(v)[0] - view(v)[1])  # within-state, across draws  # noqa: E731
    even = lambda v: (lambda o: o - o.mean(0))(view(v)[0] + view(v)[1])  # noqa: E731
    base_mu = [m[None] for m in mus]
    layer_only = lambda *Ls: torch.stack([torch.zeros_like(du[:, 0]) if not any(L.start <= i < L.stop for L in Ls) else du[:, i] for i in range(134)], -1)  # noqa: E731
    Hd = torch.diagonal(Hq / S, dim1=1, dim2=2)
    predict = {"critic": Q(xx, du, scu), "composed (g3 + real actor)": Q(xx, composed_du(xx, du), scu),
               "critic, hidden inputs only": Q(xx, layer_only(L1, L2), scu), "critic, output inputs only": Q(xx, layer_only(L3), scu)}
    predict["diagonal curvature only"] = Q(xx, zero[:1].expand_as(du), scu) + 0.5 * (Hd[:B].repeat(2 * P, 1) * du.square()).sum(-1)
    truth = {m: rollout(raw_rep, W, base_mu, m, frame, 500) for m in (1, 5, 15, 50, 500)}
    out["truth"] = {
        "std_return_across_draws": {m: float(view(v).flatten(0, 1).std(0).mean()) for m, v in truth.items()},
        "odd": {k: {m: round(corr(odd(p), odd(v)), 3) for m, v in truth.items()} for k, p in predict.items() if "diagonal" not in k},
        "even": {k: {m: round(corr(even(p), even(v)), 3) for m, v in truth.items()} for k, p in predict.items()},
        "control: other horizons vs 500": {m: round(corr(odd(v), odd(truth[500])), 3) for m, v in truth.items()},
        "control: Q vs return across states": round(corr(view(predict["critic"]).mean((0, 1)), view(truth[500]).mean((0, 1))), 3),
        "corr_standard_error": (B * (P - 1)) ** -0.5,
        "noise_vs_mean_return": [float(truth[500].mean()), float(rollout(raw0, base_mu, base_mu, 0, frame, 500).mean())],
    }

    # --- 5. Does the hidden update improve the simulated return? Same KL per layer for every candidate.
    x_all = norm(raw_all)
    g_u, _, mc, _ = pc.compute_detached_actor_gradients(actor, critic, x_all, actor_eval_pairs=4)
    gc_u = torch.zeros_like(g_u)
    for z in torch.randn(4, *g_u.shape, device="cuda"):
        for sign in (1, -1):
            d = (mc["scale_u"] * z * sign)
            gc_u += torch.cat([vmap(grad(Qc1))(*v) for v in zip(d.split(2048), x_all.split(2048), mc["scale_u"].split(2048))]) / 8

    def steps(gu):
        D, eta, _, _ = pc.solve_layer_natural_steps(mc["h_augs"], gu, mc["var_u"], actor.layer_slices, r_layers=mc["r_layers"], sigma=mc["sigma"])
        return [(e * d).float() for e, d in zip(eta, D)]

    learned, chain = steps(g_u), steps(gc_u)
    keep = lambda D, layers: [d if l in layers else torch.zeros_like(d) for l, d in enumerate(D)]  # noqa: E731
    cand = {"learned l1": keep(learned, [0]), "chain l1": keep(chain, [0]), "learned l2": keep(learned, [1]), "chain l2": keep(chain, [1]),
            "l3": keep(learned, [2]), "learned l1+l2": keep(learned, [0, 1]), "chain l1+l2": keep(chain, [0, 1]),
            "learned all": learned, "chain all": keep(chain, [0, 1])[:2] + [learned[2]]}
    for r in range(8):
        rnd = steps(gm.std() * torch.randn_like(g_u))
        cand[f"random{r} l1+l2"] = keep(rnd, [0, 1])
    N = 2048
    raw0 = raw_all[torch.randperm(len(raw_all), device="cuda")[:N]]
    e = [torch.randn(N // 2, *m.shape, device="cuda") for m in mus]
    noise = [torch.cat([a, -a]) * (sg / d**0.5)[None, :, None] for a, sg, d in zip(e, sig, fan)]
    a, b = learned[0], chain[0]
    rest = a - (a * b).sum() / b.square().sum() * b  # what the chain rule does not explain
    cand["learned l1 without chain part"] = [rest * a.norm() / rest.norm(), torch.zeros_like(learned[1]), torch.zeros_like(learned[2])]
    plan = [("reference", learned, 0.0)] + [(name, D, sign) for name, D in cand.items() for sign in (4.0, -4.0)]
    values = []
    for i in range(0, len(plan), 9):  # one batched simulation per 9 policies
        W = [torch.cat([m + sign * D[l] + noise[l] for _, D, sign in plan[i : i + 9]]) for l, m in enumerate(mus)]
        k = len(plan[i : i + 9])
        values += rollout(raw0.repeat(k, 1), W, W, 500, frame, 500).view(k, N)
    out["update"] = {"reference": float(values[0].mean())}
    for j, name in enumerate(cand):
        diff = 0.5 * (values[1 + 2 * j] - values[2 + 2 * j])  # central difference cancels even terms
        out["update"][name] = round(float(diff.mean()), 2)
        if "random" not in name:
            out["update"][name + " t"] = round(float(diff.mean() / (diff.std() / N**0.5)), 1)
    out["update_cos_learned_chain_l1_l2"] = [cos(learned[l], chain[l]) for l in (0, 1)]

    # --- 6. How much of theta_e survives one TD bootstrap? Overlap of consecutive layer inputs in visited trajectories.
    mean = actor.forward_mean_detached(x_all)
    out["memory"] = {}
    for l, h in enumerate(mean["h_augs"]):
        h = h.view(512, 16, -1)
        n2 = h.square().sum(-1)
        ov = lambda k: (h[:-k] * h[k:]).sum(-1)  # noqa: E731, B023
        c1 = ov(1) / n2[:-1]
        row = {"du_next_r2_ceiling": float((ov(1).square() / (n2[:-1] * n2[1:])).mean())}
        for k in (5, 15, 50):
            td = torch.stack([c1[i : 511 - k + 1 + i] for i in range(k)]).prod(0)
            row[f"lag{k}_true_vs_td"] = [round(float((ov(k) / n2[:-k]).mean()), 3), round(float(td.mean()), 3)]
        out["memory"][f"l{l + 1}"] = row
    return out


results = Path(__file__).parent / "results"
results.mkdir(exist_ok=True)
for p in sys.argv[1:]:
    r = probe(p)
    (results / f"{Path(p).stem}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1), flush=True)
