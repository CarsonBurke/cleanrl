"""Networks, steps and layers for the comparisons of RESULTS.md."""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.td7.encoderdoubt import td7_encoder_tape_v1 as plain  # noqa: E402
from cleanrl.td7.selves import td7_practice_value_v7 as practice  # noqa: E402

DEVICE = torch.device("cuda")
TAPE = Path("runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259")
LAYERS = ["zs", "zsa", "critic 1", "critic 2"]


class Net:
    """The layers of one saved network. ``path`` None: untrained, drawn with ``seed``."""

    def __init__(self, path, wants, dim=25, seed=0):
        torch.manual_seed(seed)
        saved = torch.load(path, map_location="cpu", weights_only=False) if path else {}
        self.wants, self.raw = wants, wants and list(saved.get("positions", range(8)))
        if path:
            dim = saved["fixed_encoder"]["zs1.weight"].shape[1]
        module = practice if wants else plain
        self.encoder = module.Encoder(dim, 6)
        self.critic = practice.TwinCritic(dim, 6, 18) if wants else plain.Critics(dim, 6)
        if path:
            self.encoder.load_state_dict(saved["fixed_encoder"])
            self.critic.load_state_dict(saved["critic"])
        self.encoder.to(DEVICE)
        self.critic.to(DEVICE)

    @torch.no_grad()
    def __call__(self, steps, layers=LAYERS, chunk=100000):
        """(rows, 256 per layer) on the GPU."""
        out = []
        for i in range(0, len(steps["action"]), chunk):
            state, action = steps["state"][i : i + chunk], steps["action"][i : i + chunk]
            if self.wants:
                state, want = torch.from_numpy(practice.make_sense(self.raw)(state)).to(DEVICE), torch.from_numpy(steps["want"][i : i + chunk]).to(DEVICE)
            else:
                state, want = torch.from_numpy(state).to(DEVICE), None
            action = torch.from_numpy(action).to(DEVICE)
            zs = self.encoder.zs(state)
            zsa = self.encoder.zsa(zs, action)
            critic, extra = self.critic, (want,) if self.wants else ()
            first = critic.q0(torch.cat([state, action, *extra], 1)).view(len(state), 2, 256)
            h = practice.avg_l1_norm(first).transpose(0, 1)
            h = torch.nn.functional.elu(critic.q1(torch.cat([h, torch.cat([zsa, zs, *extra], 1).expand(2, -1, -1)], 2)))
            h = torch.nn.functional.elu(critic.q2(h))
            got = {"zs": zs, "zsa": zsa, "critic 1": h[0], "critic 2": h[1]}
            out.append(torch.cat([got[x] for x in layers], 1))
        return torch.cat(out)


def raw_input(steps, wants):
    state = practice.make_sense(range(8))(steps["state"]) if wants else steps["state"]
    return torch.from_numpy(np.concatenate([state, steps["action"], *([steps["want"]] if wants else [])], 1).astype(np.float32)).to(DEVICE)


def saved_networks(life):
    """{step: path} of a practice life, e.g. practice_value_v7."""
    folder = glob.glob(f"runs/HalfCheetah-v4__td7_{life}__1__*")[0]
    return dict(sorted((int(Path(p).name[4:].split(".")[0]), p) for p in glob.glob(f"{folder}/pay_*.cleanrl_model")))


def tape():
    """All steps of the plain life. Rows [state 18 | action 6 | next 18 | reward | not done]."""
    rows = np.fromfile(TAPE / "life.f32", np.float32).reshape(-1, 44)
    return dict(state=rows[:, :18], action=rows[:, 18:24], change=rows[:, 24:42] - rows[:, :18], pay=rows[:, 42])


def lived(run, step):
    """25 episodes of 1000 steps with the saved policy, one after the other; ``ok`` False from where the simulator broke or a new life began."""
    z = np.load(f"/var/tmp/practice/lives/{run}_{step}.npz")
    out = {a: z[f"life_{b}"].swapaxes(0, 1).reshape(25000, *z[f"life_{b}"].shape[2:]) for a, b in dict(state="obs", action="act", next="nxt", want="want", pay="rew", broke="broke", first="first").items()}
    out["change"] = out.pop("next") - out["state"]
    return out


def relived():
    """v8's first 100k steps lived again, with the wants of the recorded life."""
    rows = torch.load("/var/tmp/infogain/own/fork.pt", map_location="cpu", weights_only=False, mmap=True)["storage"].numpy()
    want = np.zeros((len(rows), 18), np.float32)
    want[:, 0] = 1
    for line in open(glob.glob("runs/*practice_value_v8__1__*/stretches.jsonl")[0]):
        s = json.loads(line)
        if s["step"] <= len(rows):
            w = np.zeros(18, np.float32)
            w[0], w[1 + s["coord"]] = s["want"]
            want[s["step"] - s["steps"] : s["step"]] = w / np.linalg.norm(w)
    kept = rows[:, :25]
    state = np.concatenate([np.arctan2(kept[:, :8], kept[:, 8:16]), kept[:, 16:]], 1).astype(np.float64)
    first = np.arange(len(rows)) % 1000 == 0
    return dict(state=state, action=rows[:, 25:31].copy(), change=rows[:, 56:73].copy(), pay=rows[:, 73].copy(), want=want, broke=rows[:, 74] == 0, first=first)


def windows(s, length=20):
    """Non-overlapping windows inside an episode in which the want stays: rows at their first step, mean pay and change as outcomes."""
    n = len(s["pay"]) // 1000 * 1000
    start = np.arange(0, n, length)
    ok = np.ones(len(start), bool)
    if "want" in s:
        w = s["want"][:n].reshape(len(start), length, -1)
        ok = (w == w[:, :1]).all((1, 2)) & ~s["broke"][:n].reshape(-1, length).any(1) & ~s["first"][:n].reshape(-1, length)[:, 1:].any(1)
    y = [s["pay"][:n].reshape(-1, length).mean(1, keepdims=True)]
    if "want" in s:
        y.append(s["change"][:n].reshape(len(start), length, -1).mean(1))
    y = np.concatenate(y, 1)
    ok &= np.isfinite(y).all(1) & (np.abs(y) < 1e3).all(1)
    keys = [k for k in ("state", "action", "want") if k in s]
    return {k: s[k][start[ok]] for k in keys} | dict(y=y[ok].astype(np.float32), episode=start[ok] // 1000)


def single(s):
    """Every step, reward and change of all coordinates."""
    return dict(state=s["state"], action=s["action"], y=np.concatenate([s["pay"][:, None], s["change"]], 1), episode=np.arange(len(s["pay"])) // 1000)


def join(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def take(s, rows):
    return {k: v[rows] for k, v in s.items()}
