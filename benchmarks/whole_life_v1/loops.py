"""The best loop in recorded steps. Lives, metrics and the solver for LOOPS.md; the readings are in loops_read.py.

A record is a set of steps (state s, state reached z, pay r). After step i a walk may go on with any recorded step j whose start lies near z_i; its own successor lies at distance 0. A join of width d costs d steps of time, d counted
in median lengths of a lived step, so a loop's pay is  sum of pay / (steps + widths of its joins).  The best loop is found by Dinkelbach's iteration over value iteration on the GPU; it comes with the loop itself and with a proven upper bound.
"""

import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
CACHE = "/var/tmp/loops/"
TAPE = "runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/"
FORKS = dict(own="/var/tmp/infogain/own/", p2="/var/tmp/infogain/own_p2/")
FINE = "/var/tmp/practice/roll/start.full"
DEAD = -1e9


# -- lives: state (17 raw numbers) before and after every step, pay, episode
def life(name):
    if name == "tape":
        x = np.memmap(TAPE + "life.f32", np.float32, "r").reshape(-1, 44)
        raw = lambda a: np.c_[a[:, :1], np.arctan2(a[:, 16], a[:, 17]), a[:, 1:16]]  # noqa: E731
        s, z, act, pay = raw(x[:, :18]), raw(x[:, 24:42]), x[:, 18:24], x[:, 42]
    elif name in FORKS or name == "fine":
        x = torch.load(FORKS[name] + "fork.pt" if name in FORKS else FINE, map_location="cpu", weights_only=False, mmap=True)["storage"].numpy()
        raw = lambda a: np.c_[np.arctan2(a[:, :8], a[:, 8:16]), a[:, 16:25]]  # noqa: E731
        s, z, act, pay = raw(x[:, :25]), raw(x[:, 31:56]), x[:, 25:31], x[:, 73]
    else:  # an arm recorded by td7_practice_stack_v3: "recv3_control_301"
        x = np.load(arm(name) + "/steps.npy")
        x = x[: len(x) // 1000 * 1000]
        s, z, act, pay = (np.ascontiguousarray(a) for a in (x["obs"], x["obs"] + x["change"], x["action"], x["pay"]))
    return dict(s=np.asarray(s, np.float32), z=np.asarray(z, np.float32), act=np.asarray(act, np.float32), pay=np.asarray(pay, np.float64), episode=np.arange(len(s)) // 1000)


def arm(name):
    return sorted(glob.glob(f"runs/HalfCheetah-v4__{name}__*") + glob.glob(f"/var/tmp/td7_fast/rec_check/runs/HalfCheetah-v4__{name}__*"))[-1]


# -- metrics: a function from raw states to points
def raw_metric(s, random=26000):
    """Every number in units of its spread over the random phase; pitch as a place on a circle, so a full turn leads back."""
    sd = np.r_[s[:random, 0].std(), np.sqrt(np.sin(s[:random, 1]).var() + np.cos(s[:random, 1]).var()), s[:random, 2:].std(0)]

    def embed(x):
        x = torch.as_tensor(x, device="cuda").float()
        u = torch.as_tensor(sd, device="cuda").float()
        return torch.cat([x[:, :1] / u[0], x[:, 1:2].sin() / u[1], x[:, 1:2].cos() / u[1], x[:, 2:] / u[2:]], 1)

    return embed


def code_metric(name, at):
    """The learner's own code of a state at lived step ``at`` (the last encoder in force by then)."""
    from cleanrl.td7.selves import td7_practice_value_v7 as v7

    if name == "tape":
        meta, swaps = json.load(open(TAPE + "tape.json")), np.fromfile(TAPE + "swaps.i64", np.int64).reshape(-1, 2)
        size = sum(int(np.prod(shape)) for _, shape in meta["layout"])
        k = max(0, np.searchsorted(swaps[:, 0], at, "right") - 1)
        flat, state, a = torch.from_numpy(np.fromfile(TAPE + "encoders.f32", np.float32, size, offset=4 * size * k)), {}, 0
        for key, shape in meta["layout"]:
            state[key], a = flat[a : a + int(np.prod(shape))].reshape(shape), a + int(np.prod(shape))
        encoder, sense = v7.Encoder(18, 6), lambda s: np.c_[s[:, :1], s[:, 2:], np.sin(s[:, 1]), np.cos(s[:, 1])]
    else:
        encoder, sense = v7.Encoder(25, 6), v7.make_sense(range(8))
        if name in FORKS:
            state = torch.load(FORKS[name] + f"past_{min((k for k in (50, 75, 100) if 1000 * k >= at), default=100)}.pt", map_location="cpu", weights_only=False)["fixed_encoder"]
        elif name == "fine":
            state = torch.load(FINE, map_location="cpu", weights_only=False, mmap=True)["nets"]["fixed_encoder"]
        else:
            state = torch.load(arm(name) + f"/pay_{at}.cleanrl_model", map_location="cpu", weights_only=False)["fixed_encoder"]
    encoder.load_state_dict(state)
    encoder.cuda()

    @torch.no_grad()
    def embed(x):
        x = torch.from_numpy(sense(np.asarray(x, np.float64)).astype(np.float32))
        return torch.cat([encoder.zs(part.cuda()) for part in x.split(50000)])

    return embed


# -- the graph
class Graph:
    """Joins from every recorded step: its own successor, the ``near`` nearest starts, and the nearest start in each of up to 128 stretches of the life."""

    def __init__(self, here, there, pay, near=64, widest=1.5, stretches=128, keep=None, follows=None):
        """here, there: points of the states before and after each step, in order of living, whole episodes of 1000. keep: steps that are in the record. follows: steps whose successor is the next row."""
        self.n = n = len(here)
        keep = torch.ones(n, dtype=torch.bool, device="cuda") if keep is None else torch.as_tensor(keep, device="cuda")
        follows = torch.arange(1, n + 1, device="cuda") % 1000 != 0 if follows is None else torch.as_tensor(follows, device="cuda")
        follows = follows & torch.cat([keep[1:], keep[:1]])
        self.unit = (there - here).norm(dim=1)[keep].median().item()
        self.pay = torch.as_tensor(pay, device="cuda").float()
        here, there = here / self.unit, there / self.unit
        block = int(np.ceil(n / 1000 / stretches)) * 1000
        pad = -n % block
        norm, to, far = here.square().sum(1), [], []
        size = 2000 if n <= 200000 else 400
        for a in range(0, n, size):
            d = (there[a : a + size].square().sum(1, keepdim=True) + norm - 2 * there[a : a + size] @ here.T).clamp(min=0)
            own = torch.arange(a, min(a + size, n), device="cuda") + 1
            on = follows[own - 1]
            d[:, ~keep] = torch.inf
            d[torch.arange(len(own), device="cuda")[on], own[on]] = 0  # exact, not up to rounding
            v1, k1 = d.topk(min(near, n), largest=False)
            v2, k2 = torch.nn.functional.pad(d, (0, pad), value=torch.inf).reshape(len(own), -1, block).min(2)
            k2 = k2 + torch.arange(k2.shape[1], device="cuda") * block
            to.append(torch.cat([k1, k2.clamp(max=n - 1)], 1).int())
            far.append(torch.cat([v1, v2], 1).sqrt())
        self.to, self.far = torch.cat(to), torch.cat(far)
        self.far[(self.far > widest) | ~keep[:, None]] = torch.inf

    def best(self, reach, extra=None, price=1.0, gap=None, alive=None, tol=0.01, sweeps=6000):
        """Best loop with joins up to ``reach``. extra: (value per step, value per join) added to the pay when choosing, e.g. a charge for free energy.
        gap: (widest, steps) lets joins beyond ``reach`` up to ``widest`` in, for ``steps`` more steps of time each. alive: steps that may be used."""
        cost = 1 + price * self.far
        ok = self.far <= reach
        if gap:
            cost, ok = torch.where(ok, cost, cost + gap[1]), self.far <= gap[0]
        to = self.to.long()
        if alive is not None:
            ok = ok & alive[to] & alive[:, None]
        gain = self.pay[:, None].expand_as(self.far)
        if extra is not None:
            gain = gain + extra
        rate, loop, value, swept, rise = -20.0, None, torch.zeros(self.n, device="cuda"), 0, np.inf
        while swept < sweeps:
            w = torch.where(ok, gain - rate * cost, DEAD)
            for _ in range(100):  # longest paths; they stop growing if and only if no loop pays more than ``rate``
                value = torch.maximum(value, (w + value[to]).amax(1))
            swept += 100
            ahead = w + value[to]
            rise = (ahead.amax(1) - value).max().item()  # no loop's pay can exceed rate + rise, whatever ``value`` is
            found = self._loop(ahead.argmax(1), to, gain, cost, ok)
            if found is not None and found[0] > rate + 1e-5:
                rate, loop = found
                continue
            if rise < tol:
                break
        if loop is None:
            return dict(rate=-np.inf, bound=-np.inf, loop=None)
        return dict(rate=rate, bound=rate + max(rise, 0.0), loop=loop)

    def _loop(self, pick, to, gain, cost, ok):
        """The best loop that the choice ``pick`` runs into: (rate, [steps, joins])."""
        row = torch.arange(self.n, device="cuda")
        step = torch.where(ok[row, pick], to[row, pick], row)  # a dead end stays where it is
        dead = ~ok[row, pick]
        jump = step
        for _ in range(18):  # 2^18 steps on: everything is on its loop
            jump = jump[jump]
        on = torch.unique(jump)
        on = on[~dead[on]]
        if not len(on):
            return None
        # name each loop by its smallest step, sum along it
        name, g, c, j = on.clone(), gain[on, pick[on]].double(), cost[on, pick[on]].double(), step
        full = lambda x: torch.zeros(self.n, dtype=x.dtype, device="cuda").index_put((on,), x)  # noqa: E731
        low = full(name)
        for _ in range(18):
            low = torch.where(torch.zeros(self.n, dtype=torch.bool, device="cuda").index_fill(0, on, True), torch.minimum(low, low[j]), low)
            j = j[j]
        g = torch.zeros(self.n, dtype=torch.double, device="cuda").index_add_(0, low[on], g)
        c = torch.zeros(self.n, dtype=torch.double, device="cuda").index_add_(0, low[on], c)
        ratio = torch.where(c > 0, g / c.clamp(min=1e-9), -torch.inf)
        start = ratio.argmax()
        out, at = [], start.item()
        move, chosen = step.cpu().numpy(), pick.cpu().numpy()
        while True:
            out.append((at, chosen[at]))
            at = move[at]
            if at == start.item():
                break
        return ratio[start].item(), np.array(out)

    def tell(self, loop, data):
        """What the found loop is made of."""
        i, k = loop[:, 0], loop[:, 1]
        far = self.far[torch.as_tensor(i).cuda(), torch.as_tensor(k).cuda()].cpu().numpy().astype(float)
        j, wrap = np.roll(i, -1), lambda a: (a + np.pi) % (2 * np.pi) - np.pi
        turn = wrap(data["z"][i, 1] - data["s"][i, 1]).sum() + wrap(data["s"][j, 1] - data["z"][i, 1]).sum()
        out = dict(steps=len(i), pay=data["pay"][i].mean(), joins=int((far > 0).sum()), widths=far.sum(), widest=far.max(), turns=turn / 2 / np.pi,
                   speed_free=(data["s"][j, 8] - data["z"][i, 8]).sum(), episodes=len(np.unique(i // 1000)), first=int(i.min()), last=int(i.max()))
        if "energy" in data:
            out["energy_free"] = float((data["energy"][j, 0] - data["energy"][i, 1]).sum())
            out["work"] = float(np.maximum(data["energy"][i, 1] - data["energy"][i, 0], 0).sum())
        return out

    def charge(self, before, after):
        """What a join gives for free, by the value of ``before`` at the state jumped to less ``after`` at the state reached."""
        b, a = (torch.as_tensor(x, device="cuda").float() for x in (before, after))
        return b[self.to.long()] - a[:, None]

    def honest(self, reach, free, scales=(0.0, 0.01, 0.03, 0.1, 0.3, 1.0), **more):
        """Upper bound on the pay of loops whose joins give no ``free`` on net: the least over a price of it (Lagrange)."""
        found = [(self.best(reach, extra=-m * free, **more), m) for m in scales]
        best = min(found, key=lambda x: x[0]["bound"])
        return best[0]["bound"], best[1]


def energy(name, data, upto):
    """Mechanical energy before and after every step, J, from the state alone (MuJoCo's mass matrix and gravity); kept on disk."""
    path = f"{CACHE}{name}_{upto}_energy.npy"
    if not os.path.exists(path):
        import gymnasium as gym
        import mujoco

        env = gym.make("HalfCheetah-v4").unwrapped
        m, d = env.model, env.data
        m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        out = np.zeros((upto, 2), np.float32)
        for col, key in enumerate("sz"):
            for t, x in enumerate(data[key][:upto].astype(float)):
                if col == 0 and t % 1000 and t:
                    out[t, 0] = np.nan
                    continue
                d.qpos[0], d.qpos[1:], d.qvel[:] = 0, x[:8], x[8:]
                mujoco.mj_fwdPosition(m, d)
                mujoco.mj_energyPos(m, d), mujoco.mj_energyVel(m, d)
                out[t, col] = d.energy.sum()
        inner = np.isnan(out[:, 0])
        out[inner, 0] = out[np.flatnonzero(inner) - 1, 1]
        os.makedirs(CACHE, exist_ok=True)
        np.save(path, out)
    return np.load(path)
