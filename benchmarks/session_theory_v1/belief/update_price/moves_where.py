# What marks the rows where raw's slope error is many times what it foretold? Measurement on moves_local.py's saved forecasts of the varied lives; nothing here feeds a belief.
# Slope error^2 of a row: truth less mean slope, summed over 17 outputs and 6 acts, smooth rows by .001 differences, others by .05, over raw's foretold.
# Marks: known before the act's answer from earlier rows alone (B); true of the place but only the simulator tells (S); only seen afterwards (A).
# For each: chance that an "other" row outranks a smooth one (.5 = blind), the same for the tenth of rows with most met/foretold, and met/foretold by fifths of the mark.
# Then how much of it the place (state, act) can tell at all: a GP on log(met/foretold) from 23 numbers, or from the marks, fitted on other episodes' true errors and read on the ones left out.
#   moves_where.py LIFE
import sys, math, time, numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; KEPT = "/var/tmp/oab/leak/kept_300000.pt"; life_ = sys.argv[1]; ROWS = "/var/tmp/oab/leak/varied_lives_50000.pt"; sys.argv = [sys.argv[0], life_, "10000", "tilt"]  # the last word leaves out the head's nets, which nothing here reads
log = SummaryWriter(f"runs/HalfCheetah-v4__{'moves_where_life' + life_}__1__{int(time.time())}")
head = open(FOLDER + "moves_matern.py").read().split("\nfor k in range(17):")[0].split("\nif again_only:")[0]; belief = open(FOLDER + "moves_belief.py").read(); assert belief.count(KEPT) == 1 and head.count('moves_belief.py").read()') == 1
exec(head.replace('moves_belief.py").read()', f'moves_belief.py").read().replace("{KEPT}", "{ROWS}")')); say = lambda x: " ".join(f"{y:.2g}" for y in x); assert turn == n
d = torch.load(f"/var/tmp/oab/leak/local_varied_{life_}_10000.pt", weights_only=False); at, kind, L = d["at"], d["kind"], d["laws"]; N = len(at); smooth = (kind == 0)[:, None, None]; J = torch.where(smooth, d["J"][0], d["J"][1]); pick = lambda s: torch.where(smooth, d["fine_" + s], d["wide_" + s]); a0 = torch.tensor([q["a0"] for q in L], dtype=dd)
err = (J - pick("said")).square(); told = a0[:, None] * pick("var"); met, fore = err.sum((1, 2)), told.sum((1, 2)); ratio = met / fore; ep = at // 1000; r = rows[at].to(dev); x0 = (r[:, :23] - mx) / sx
# --- the simulator's facts
env = gym.make("HalfCheetah-v4").unwrapped; env.reset(seed=0); m, s = env.model, env.data; LIMIT, SLIDE = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT), int(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE)
def go(q, act):
    """per frame of the turn: touching pairs, joint limits pressed, contacts that slide; and the largest contact force, limit force"""
    mujoco.mj_resetData(m, s); s.qpos[1:], s.qvel[:], s.ctrl[:] = q[:8], q[8:17], act; feet, limits, slides, force = [], [], [], [0., 0.]
    for _ in range(5):
        mujoco.mj_step(m, s); ne = s.nefc; kind_, id_, state, f = s.efc_type[:ne], s.efc_id[:ne], s.efc_state[:ne], s.efc_force[:ne]; lim = kind_ == LIMIT; on = lim & (np.abs(f) > 0)
        feet.append(frozenset((c.geom1, c.geom2) for c in s.contact)); limits.append(frozenset(id_[on].tolist())); slides.append(tuple(sorted((int(t), int(i), int(z)) for t, i, z in zip(kind_[~lim], id_[~lim], state[~lim])))); force = [max(force[0], np.abs(f[~lim]).max(initial=0)), max(force[1], np.abs(f[on]).max(initial=0))]
    return feet, limits, slides, force
S = np.zeros((N, 9))
tag = lambda t: ''.join(c if c.isalnum() else '_' for c in t)
for i, q in enumerate(rows[at].double().numpy()):
    mid = go(q, q[17:23]); flip = [False] * 3
    for j in range(6):
        for h in (.05, -.05): a = q[17:23].copy(); a[j] = np.clip(a[j] + h, -1, 1); g = go(q, a); flip = [f or g[b] != mid[b] for b, f in enumerate(flip)]
    if i % 500 == 0: log.add_scalar('progress/rows_simulated', i, i)
    S[i] = [len(mid[0][0]) > 0, len(set(mid[0])) > 1, len(set(mid[1])) > 1, len(set(mid[2])) > 1, *flip, *mid[3]]
S = torch.tensor(S); names = ["touching at the start", "feet change within the turn", "joint limits change within the turn", "contact force regime changes within the turn", "a .05 act changes feet", "a .05 act changes joint limits pressed", "a .05 act changes the contact force regime", "largest contact force", "largest limit force"]
print(f"== varied life {life_}: {N} rows, smooth {(kind == 0).sum()}, near {(kind == 1).sum()}, other {(kind == 2).sum()}"); share = lambda q: say([S[q][:, j].mean().item() for j in range(9)])
print("   simulator's facts: " + ", ".join(names) + "\n      " + "\n      ".join(f"{t}: {share(kind == i)}" for i, t in enumerate(("smooth", "near", "other"))), flush=True)
order = met.argsort(descending=True); print(f"   share of all slope error^2 in the worst 1, 5, 10% of rows: {say([(met[order[: int(N * p)]].sum() / met.sum()).item() for p in (.01, .05, .1)])}; median met/foretold by kind {say([ratio[kind == i].median().item() for i in range(3)])}; true slope^2 by kind {say([J[kind == i].square().sum((1, 2)).mean().item() for i in range(3)])}, error over it {say([(met[kind == i].sum() / J[kind == i].square().sum()).item() for i in range(3)])}")
print(f"   met/foretold by output, other: {say((err[kind == 2].sum((0, 2)) / told[kind == 2].sum((0, 2))).tolist())}; by act, other: {say((err[kind == 2].sum((0, 1)) / told[kind == 2].sum((0, 1))).tolist())}")
# --- the belief's own slopes at stored rows, and the true slopes there
MANY = 16; B = {}; spread_, dist, gap, own = torch.zeros(4, N, 17, dtype=dd); slope_near = []; stay = x[:n]
with torch.no_grad():
    for k in range(17):
        v, l = L[k]["index"], L[k]["lengths"].to(dev); z = stay / l; t = y[:n, k]; K = Matern.apply(gap2(z, z), v); K.diagonal().add_(rounding[k] + L[k]["jitter"]); alpha = torch.cholesky_solve(t[:, None], torch.linalg.cholesky(K))[:, 0]; del K
        def slope(p):
            out = []
            for j in range(6): e = torch.zeros(23, device=dev, dtype=dd); e[17 + j] = .05 / sx[17 + j]; out.append((Matern.apply(gap2((p + e) / l, z), v) @ alpha - Matern.apply(gap2((p - e) / l, z), v) @ alpha) / (2 * e[17 + j]))
            return torch.stack(out, 1)
        at_rows = torch.cat([slope(b) for b in stay.split(2000)]); near_d, near_i = torch.cdist(x0 / l, z).topk(MANY, largest=False); mine = slope(x0); hers = at_rows[near_i]
        spread_[:, k] = (hers - hers.mean(1, keepdim=True)).square().sum((1, 2)).cpu() / (MANY - 1); gap[:, k] = (mine - hers[:, 0]).square().sum(1).cpu(); own[:, k] = mine.square().sum(1).cpu(); dist[:, k] = near_d[:, 0].cpu()
        log.add_scalar('progress/outputs_done', k + 1, k)
        if k == 0: total = torch.zeros(N, n, device=dev)
        total += torch.cdist((x0 / l).float(), z.float()).square() / 17
nearest = total.topk(4, largest=False).indices.cpu(); where = torch.cat([keep.nonzero()[:, 0]]).cpu()[nearest]; true = []
def true_slope(q):
    def end(act): mujoco.mj_resetData(m, s); s.qpos[1:], s.qvel[:], s.ctrl[:] = q[:8], q[8:17], act; [mujoco.mj_step(m, s) for _ in range(5)]; return np.concatenate([s.qpos[1:], s.qvel])
    out = np.zeros((17, 6))
    for j in range(6): a, b = q[17:23].copy(), q[17:23].copy(); a[j], b[j] = min(1, a[j] + .05), max(-1, b[j] - .05); out[:, j] = (end(a) - end(b)) / (a[j] - b[j])
    return out
units = (sx[17:23] / sy[:, None]).cpu(); first = life_row0 = rows[where.flatten()].double().numpy(); near_true = torch.tensor(np.stack([true_slope(q) for q in first])).view(N, 4, 17, 6) * units; J05 = d["J"][1]
apart = (near_true - J05[:, None]).square().sum((2, 3)); among = near_true.var(1).sum((1, 2)); line = lambda q: say([q[kind == i].mean().item() for i in range(3)])
print(f"   by kind (smooth, near, other): true slopes of the 4 nearest stored rows differ from the row's own by {line(apart.mean(1))}, among themselves (variance) {line(among)}; belief's error {line(met)}")
# --- the marks
z2 = (d["miss"].square() / (a0 * d["q"])).sum(1); zb = (d["miss_before"].square() / (a0 * d["q_before"])).sum(1)
marks = {"B foretold slope error^2": fore, "B local scale": (d["A"] / a0).log().mean(1), "B distance to the nearest row": dist.mean(1), "B foretold miss^2 of the move": (a0 * d["q"]).sum(1), "B its slopes disagree among 16 nearest rows": spread_.sum(1), "B its slope here less the nearest row's": gap.sum(1), "B size of its slope": own.sum(1), "B surprise of the turn before": zb,
         "S true slopes disagree among 4 nearest rows": among, "S largest contact force": S[:, 7], "S largest limit force": S[:, 8], "S feet change within the turn": S[:, 1], "S force regime changes within the turn": S[:, 3], "S a .05 act changes the force regime": S[:, 6], "S a .05 act changes limits pressed": S[:, 5], "A surprise of the row itself": z2, "A true slope^2": J.square().sum((1, 2))}
def rank(q): _, inv, c = q.unique(return_inverse=True, return_counts=True); return (c.cumsum(0) - (c - 1) / 2.)[inv]
def outranks(q, yes, no): both = torch.cat([q[yes], q[no]]); p = yes.sum().item(); return ((rank(both)[:p].sum() - p * (p + 1) / 2) / (p * no.sum())).item()
worst = torch.zeros(N, dtype=torch.bool); worst[ratio.argsort(descending=True)[: N // 10]] = True
def by_episode(q, yes, no): v = torch.tensor([outranks(q[(ep != i)], yes[ep != i], no[ep != i]) for i in ep.unique()]); return (((v - v.mean()).square().sum() * (len(v) - 1) / len(v)).sqrt()).item()  # leaving an episode out
def show(t, q):
    log.add_scalar(f'other_over_smooth/{tag(t)}', outranks(q, kind == 2, kind == 0), 0); log.add_scalar(f'worst_tenth_over_rest/{tag(t)}', outranks(q, worst, ~worst), 0); [log.add_scalar(f'met_over_foretold_by_fifth/{tag(t)}', (met[p].sum() / fore[p].sum()).item(), i) for i, p in enumerate(q.argsort(stable=True).chunk(5))]
    print(f"      {t}: other over smooth {outranks(q, kind == 2, kind == 0):.2f} +- {by_episode(q, kind == 2, kind == 0):.2f}; worst tenth over the rest {outranks(q, worst, ~worst):.2f} +- {by_episode(q, worst, ~worst):.2f}; met/foretold by fifths {say([(met[p].sum() / fore[p].sum()).item() for p in q.argsort(stable=True).chunk(5)])}", flush=True)
print("   marks, B known before from earlier rows, S the simulator's, A only afterwards"); [show(t, q) for t, q in marks.items()]
# --- how much can be told at all
def told_by(X):
    X = (X - X.mean(0)) / X.std(0).clamp(min=1e-9); X = X.to(dev); g = ratio.log().to(dev); fold = (ep.unique(return_inverse=True)[1] % 5).to(dev); out = torch.zeros(N, dtype=dd)
    for f in range(5):
        a, b = fold != f, fold == f; mu = g[a].mean(); best = None; D2 = gap2(X[a], X[a])
        for l in (1, 2, 4, 8, 16):
            for noise in (.1, .3, 1, 3, 10):
                l_ = l * math.sqrt(X.shape[1] / 4); C = torch.linalg.cholesky(Matern.apply(D2 / l_ ** 2, 1.5) + noise * torch.eye(int(a.sum()), device=dev, dtype=dd)); w = torch.cholesky_solve((g[a] - mu)[:, None], C)[:, 0]; e = .5 * a.sum() * ((g[a] - mu) @ w / a.sum()).log() + C.diagonal().log().sum()
                if best is None or e < best[0]: best = (e, l_, w)
        out[b.cpu()] = (mu + Matern.apply(gap2(X[b], X[a]) / best[1] ** 2, 1.5) @ best[2]).cpu()
    g = g.cpu(); print(f"      explains {1 - (g - out).square().sum() / (g - g.mean()).square().sum():.2f} of the variance of log(met/foretold)"); return out
logs = lambda names_: torch.stack([marks[q] if q == "B local scale" else (marks[q] + 1e-9).log() for q in marks if q[0] in names_], 1)
print("   told on episodes left out, fitted to true errors on others"); [show(t, told_by(X)) for t, X in (("from the state alone", x0[:, :17].cpu()), ("from state and act", x0.cpu()), ("from the B marks", logs("B")), ("from the B marks, state and act", torch.cat([logs("B"), x0.cpu()], 1)), ("from the B and S marks", torch.cat([logs("B"), marks["S true slopes disagree among 4 nearest rows"][:, None].log(), S], 1)))]
torch.save(dict(marks=marks, S=S, ratio=ratio, met=met, fore=fore, kind=kind, apart=apart, among=among), f"/var/tmp/oab/leak/where_varied_{life_}.pt")
[log.add_scalar('met_over_foretold/by_kind_smooth_near_other', (met[kind == i].sum() / fore[kind == i].sum()).item(), i) for i in range(3)]; log.close()
