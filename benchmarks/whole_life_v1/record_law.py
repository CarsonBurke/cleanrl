"""Laws of the body fitted to the first steps of a life, for RECORD_KNOWS.md: records, two forms, stacked fitting, runs.

flat     a network gives the 17 changes of one step and the pay
stepped  a network gives the change of the nine velocities over a fifth of a step and is applied five times; positions follow from the velocities, pay is the mean forward velocity less .1 x act^2

Many laws are fitted at once as one stack of weights (member, in, out), each member on its own record, with its own rate and decay. The whole update is one captured CUDA graph.
"""

import glob
import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
from loops import life  # noqa: E402

OUT = "/var/tmp/record_knows/"
PITCH, DT = 1, 0.05
H = DT / 5


# -- records
def record(name):
    """Every step of a life: s, d (change), act, pay, episode of 1000 steps. Pitch is an angle, its change the short way round."""
    if name == "relived":  # 140k: the 100k of own/fork.pt and 40k more, half of them practised forward pitch
        x = torch.load("/var/tmp/infogain/pay/start_b1.full", map_location="cpu", weights_only=False, mmap=True)["storage"].numpy()
        raw = lambda a: np.c_[np.arctan2(a[:, :8], a[:, 8:16]), a[:, 16:25]]  # noqa: E731
        s, z, act, pay = raw(x[:, :25]), raw(x[:, 31:56]), x[:, 25:31], x[:, 73]
    else:
        x = life({"plain": "tape", "second": "whole_life_rec_v1_control_301"}.get(name, name))
        s, z, act, pay = x["s"], x["z"], x["act"], x["pay"]
    d = np.asarray(z - s, np.float32)
    d[:, PITCH] = (d[:, PITCH] + np.pi) % (2 * np.pi) - np.pi
    return dict(s=np.asarray(s, np.float32), d=d, act=np.asarray(act, np.float32), pay=np.asarray(pay, np.float32))


class Records:
    """All records one behind the other on the GPU; a law's data are episodes (numbers counted from the start of this heap)."""

    def __init__(self, names):
        self.at, parts = {}, []
        for name in names:
            self.at[name] = sum(len(p["s"]) for p in parts) // 1000
            parts.append(record(name))
            parts[-1] = {k: v[: len(v) // 1000 * 1000] for k, v in parts[-1].items()}
        self.s, self.d, self.act, self.pay = (torch.from_numpy(np.concatenate([p[k] for p in parts])).cuda() for k in ("s", "d", "act", "pay"))

    def add(self, name, s, d, act, pay):
        assert len(s) % 1000 == 0
        self.at[name] = len(self.s) // 1000
        self.s, self.d, self.act, self.pay = (torch.cat([a, torch.as_tensor(b, device="cuda").float()]) for a, b in zip((self.s, self.d, self.act, self.pay), (s, d, act, pay)))

    def episodes(self, name, which):
        return self.at[name] + np.asarray(which)


# -- laws
def sense(s):
    return torch.cat([s[..., :1], s[..., 1:2].sin(), s[..., 1:2].cos(), s[..., 2:]], -1)


class Laws:
    """A stack of laws. ``rows``: per member the steps it is fitted on (indices into the heap)."""

    def __init__(self, form, heap, rows, width=512, depth=3, seeds=None):
        self.form, self.K, self.width, self.depth = form, len(rows), width, depth
        stat = lambda f: torch.stack([f(torch.as_tensor(r, device="cuda")) for r in rows])[:, None]  # noqa: E731
        self.mean = stat(lambda r: sense(heap.s[r]).mean(0))
        self.sd = stat(lambda r: sense(heap.s[r]).std(0))
        self.unit = stat(lambda r: torch.cat([heap.d[r].std(0), heap.pay[r].std()[None]]))  # what one step usually changes; errors are counted in it
        self.low, self.high = stat(lambda r: heap.s[r].min(0).values), stat(lambda r: heap.s[r].max(0).values)
        middle, half = (self.low + self.high) / 2, (self.high - self.low) / 2
        self.low, self.high = middle - 2 * half, middle + 2 * half
        self.low[..., PITCH], self.high[..., PITCH] = -torch.inf, torch.inf
        sizes = [18 + 6] + [width] * depth + [18 if form == "flat" else 9]
        self.params = []
        seeds = range(self.K) if seeds is None else seeds
        gens = [torch.Generator("cuda").manual_seed(int(k)) for k in seeds]
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            gain = 0.1 if i == depth else 1.0
            w = torch.stack([torch.randn(a, b, device="cuda", generator=g) for g in gens]) * gain / a**0.5
            self.params += [w.requires_grad_(), torch.zeros(self.K, 1, b, device="cuda").requires_grad_()]

    def pick(self, members):
        """The same laws, only these members (repeats allowed)."""
        new = object.__new__(Laws)
        new.__dict__.update(self.__dict__)
        i = torch.as_tensor(members, device="cuda")
        for k in ("mean", "sd", "unit", "low", "high"):
            setattr(new, k, getattr(self, k)[i])
        new.params, new.K = [p.detach()[i] for p in self.params], len(i)
        return new

    def state(self):
        return dict(form=self.form, width=self.width, depth=self.depth, params=[p.detach().cpu() for p in self.params], **{k: getattr(self, k).cpu() for k in ("mean", "sd", "unit", "low", "high")})

    @staticmethod
    def load(f):
        new = object.__new__(Laws)
        new.__dict__.update({k: ([p.cuda() for p in v] if k == "params" else v.cuda() if hasattr(v, "cuda") else v) for k, v in f.items()})
        new.K = new.params[0].shape[0]
        return new

    def net(self, s, act):
        x = torch.cat([(sense(s) - self.mean) / self.sd, act], -1)
        for i in range(self.depth):
            x = torch.nn.functional.silu(torch.baddbmm(self.params[2 * i + 1], x, self.params[2 * i]))
        return torch.baddbmm(self.params[-1], x, self.params[-2])

    def step(self, s, act):
        """(member, start, 17), (member, start, 6) -> next state (pitch goes on past half a turn), pay"""
        if self.form == "flat":
            out = self.net(s, act) * self.unit
            return s + out[..., :17], out[..., 17]
        q, v, gone = s[..., :8], s[..., 8:], 0.0
        for _ in range(5):
            v = v + self.net(torch.cat([q, v], -1), act) * self.unit[..., 8:17]
            q = q + H * v[..., 1:]
            gone = gone + v[..., 0]
        return torch.cat([q, v], -1), gone / 5 - 0.1 * act.square().sum(-1)

    @torch.no_grad()
    def run(self, s, acts, steps):
        """``acts``: a tensor (member, start, step, 6) or a function of the state. Returns pay (member, start, step), the states, and the share of runs held at the bound."""
        pay, states, held = [], [s], torch.zeros(s.shape[:2], dtype=torch.bool, device="cuda")
        for t in range(steps):
            z, r = self.step(s, acts(s) if callable(acts) else acts[:, :, t])
            z = torch.nan_to_num(z)
            s = torch.minimum(torch.maximum(z, self.low), self.high)
            held |= (s != z).any(-1)
            pay.append(torch.nan_to_num(r))
            states.append(s)
        return torch.stack(pay, -1), torch.stack(states, 2), held


def fit(laws, heap, rows, updates, rate, decay, batch=256, several=1, seed=1, log=None, state_noise=0.0):
    """AdamW with a cosine rate, everything in one captured graph. ``rows``: per member the steps allowed as starts; ``rate``, ``decay``: one per member. ``several``: steps in a row the error is taken over."""
    torch.manual_seed(seed)
    K = laws.K
    count = torch.tensor([len(r) for r in rows], device="cuda").float()[:, None]
    table = torch.zeros(K, max(map(len, rows)), dtype=torch.long, device="cuda")
    for k, r in enumerate(rows):
        table[k, : len(r)] = torch.as_tensor(r, device="cuda")
    one = lambda x: torch.as_tensor(np.broadcast_to(np.asarray(x, np.float32), (K,)).copy(), device="cuda")[:, None, None]  # noqa: E731
    rate, decay = one(rate), one(decay)
    m, v = [torch.zeros_like(p) for p in laws.params], [torch.zeros_like(p) for p in laws.params]
    clock, warm = torch.zeros((), device="cuda"), 500.0
    ahead = torch.arange(several, device="cuda")
    noise = one(state_noise) * laws.sd[..., [0, 0, *range(3, 18)]]

    def update():
        i = table.gather(1, (torch.rand(K, batch, device="cuda") * count).long())
        j = i[..., None] + ahead  # (member, start, step)
        s, d, act, pay = heap.s[i], heap.d[j], heap.act[j], heap.pay[j]
        goal = s[:, :, None] + d.cumsum(2)
        x, loss = s + noise * torch.randn_like(s), 0.0
        for t in range(several):
            x, r = laws.step(x, act[:, :, t])
            wrong = torch.cat([x - goal[:, :, t], (r - pay[:, :, t])[..., None]], -1) / laws.unit
            loss = loss + torch.nn.functional.huber_loss(wrong, torch.zeros_like(wrong), reduction="none").mean((1, 2))
        loss = loss / several
        grads = torch.autograd.grad(loss.sum(), laws.params)
        size = sum(g.square().sum((1, 2), keepdim=True) for g in grads).sqrt()
        shrink = (1.0 / (size + 1e-8)).clamp(max=1.0)
        with torch.no_grad():
            clock.add_(1)
            now = rate * torch.minimum(clock / warm, 0.5 + 0.5 * torch.cos(torch.pi * clock / updates))
            for p, g, a, b in zip(laws.params, grads, m, v):
                g = g * shrink
                a.lerp_(g, 0.1), b.lerp_(g.square(), 0.001)
                p.sub_(now * ((a / (1 - 0.9**clock)) / ((b / (1 - 0.999**clock)).sqrt() + 1e-8) + decay * p))
        return loss.detach()

    pool = torch.cuda.graph_pool_handle()
    keep = [t.detach().clone() for t in (*laws.params, *m, *v, clock)]
    for _ in range(2):
        update()
    with torch.no_grad():
        [a.copy_(b) for a, b in zip((*laws.params, *m, *v, clock), keep)]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        loss = update()
    with torch.no_grad():  # capturing runs nothing, but keep the start exact whatever it does
        [a.copy_(b) for a, b in zip((*laws.params, *m, *v, clock), keep)]
    for u in range(updates):
        graph.replay()
        if log and (u + 1) % log == 0:
            print("   ", u + 1, "loss", np.round(loss.cpu().numpy(), 4).tolist(), flush=True)
    laws.params = [p.detach().requires_grad_() for p in laws.params]
    return laws


def starts(episodes, several, rng=None, n=None):
    """Steps of these episodes with ``several`` steps left in the episode; all, or ``n`` drawn."""
    x = (np.asarray(episodes)[:, None] * 1000 + np.arange(1000 - several + 1)).ravel()
    return x if n is None else np.sort(rng.choice(x, n, replace=len(x) < n))


# -- driven by the recorded acts
def driven(laws, heap, rows, steps):
    """``rows`` (member, start). Foretold and lived pay per step, and the persistence guess: (member, start, step)."""
    i = torch.as_tensor(np.asarray(rows), device="cuda")
    j = i[..., None] + torch.arange(steps, device="cuda")
    act = heap.act[j]
    said, states, held = laws.run(heap.s[i], act, steps)
    stay = heap.s[i][..., 8:9] - 0.1 * act.square().sum(-1)
    return said, heap.pay[j], stay, states, held


# -- saved policies on the GPU
def avg_l1(x):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=1e-8)


class Policies:
    """Noiseless selves of saved TD7 networks, stacked: ``movements`` = list of (file, want or None), all of the same input layout."""

    def __init__(self, movements):
        nets = [torch.load(f, map_location="cpu", weights_only=False) for f, _ in movements]
        self.angles = nets[0]["fixed_encoder"]["zs1.weight"].shape[1] == 25
        get = lambda part, k: torch.stack([n[part][k].float() for n in nets]).cuda()  # noqa: E731
        self.zs = [(get("fixed_encoder", f"zs{i}.weight").mT, get("fixed_encoder", f"zs{i}.bias")[:, None]) for i in (1, 2, 3)]
        self.a = [(get("actor", f"l{i}.weight").mT, get("actor", f"l{i}.bias")[:, None]) for i in (0, 1, 2, 3)]
        inside = self.zs[0][0].shape[1]
        self.want = None if self.a[0][0].shape[1] == inside else torch.stack([torch.as_tensor(np.asarray(w, np.float32)) for _, w in movements]).cuda()[:, None]

    def __call__(self, s):
        """(movement, any, 17) -> (movement, any, 6)"""
        f = torch.nn.functional
        x = torch.cat([s[..., :8].sin(), s[..., :8].cos(), s[..., 8:]], -1) if self.angles else torch.cat([s[..., :1], s[..., 2:], s[..., 1:2].sin(), s[..., 1:2].cos()], -1)
        z = f.elu(torch.baddbmm(self.zs[0][1], x, self.zs[0][0]))
        z = f.elu(torch.baddbmm(self.zs[1][1], z, self.zs[1][0]))
        z = avg_l1(torch.baddbmm(self.zs[2][1], z, self.zs[2][0]))
        want = [] if self.want is None else [self.want.expand(-1, s.shape[1], -1)]
        a = avg_l1(torch.baddbmm(self.a[0][1], torch.cat([x, *want], -1), self.a[0][0]))
        a = f.relu(torch.baddbmm(self.a[1][1], torch.cat([a, z, *want], -1), self.a[1][0]))
        a = f.relu(torch.baddbmm(self.a[2][1], a, self.a[2][0]))
        return torch.tanh(torch.baddbmm(self.a[3][1], a, self.a[3][0]))


def movements():
    """name -> (family, file, want). Families are learners: what comes from one of them isn't independent."""
    out, C = {}, 17
    pay, pitch = np.eye(1 + C)[0], np.eye(1 + C)[2]
    for t in range(100, 1001, 100):
        out[f"plain_{t}"] = ("plain", f"runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/step_{t}000.cleanrl_model", None)
    for arm, name in (("control_301", "second"), ("control_302", "third"), ("practice_307", "p307"), ("practice_308", "p308"), ("practice_309", "p309"), ("practice_310", "p310")):
        folder = glob.glob(f"runs/HalfCheetah-v4__whole_life_rec_v1_{arm}__*")[0]
        for t in (50, 100, 200, 300, 400, 500):
            out[f"{name}_{t}"] = (name, f"{folder}/pay_{t}000.cleanrl_model", pay)
    out["relived_50"], out["relived_75"] = (("relived", f"/var/tmp/infogain/own/past_{t}.pt", pay) for t in (50, 75))
    for t, file in ((100, "/var/tmp/infogain/own/past_100.pt"), (140, "/var/tmp/infogain/pay/start_b1.pt")):
        out[f"relived_{t}"] = ("relived", file, pay)
        for sign in (1, -1):
            for k in range(C):
                out[f"relived_{t}{'+' if sign > 0 else '-'}{k}"] = ("relived", file, sign * np.eye(1 + C)[1 + k])
    for arm in ("on", "bare", "rays", "back", "control"):
        for run in (1, 2):
            for t in (20, 40, 60):
                file = f"/var/tmp/infogain/pay/{arm}_{run}_{t}.pt"
                out[f"{arm}{run}_{140 + t}"], out[f"{arm}{run}_{140 + t}+1"] = (f"{arm}{run}", file, pay), (f"{arm}{run}", file, pitch)
    folder = glob.glob("runs/HalfCheetah-v4__td7_practice_value_v11__1__*")[0]
    for t in range(100, 501, 100):
        out[f"v11_{t}"], out[f"v11_{t}+1"] = ("v11", f"{folder}/pay_{t}000.cleanrl_model", pay), ("v11", f"{folder}/pay_{t}000.cleanrl_model", pitch)
    return out
