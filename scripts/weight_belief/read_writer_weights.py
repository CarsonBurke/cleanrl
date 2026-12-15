"""Probe v27 reset's direct W -> writer path without replacing the acted-on W.

Paired native starts, including all terminal writes. The donor is another
independent live lane at the same age. A donor substitution changes only the
writer's 124 weight inputs. The policy and residual retain their own weights.
"""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph, graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v16 import retract
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation, episode_weights

N = 64
MODES = ("live", "initial_read", "peer_read", "zero_read", "peer_encoder_read", "peer_motor_read",
         "peer_before64", "peer_from64")


@graph_compile
def intervene(w, encoder, readout, x, units, previous, radius, initial, age):
    inputs = torch.cat((x[:, :17] * units, previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    hidden = (inputs[:, None] @ w[:, :25]).tanh()
    action = (hidden @ w[:, 25:].mT).squeeze(1).tanh()
    groups = w.view(len(MODES), -1, N, 31, 4)
    peer = groups[0].roll(N // 2, dims=1)
    read = torch.stack((groups[0], initial.view_as(groups)[1], peer, torch.zeros_like(peer),
                        torch.cat((peer[:, :, :25], groups[4, :, :, 25:]), 2),
                        torch.cat((groups[5, :, :, :25], peer[:, :, 25:]), 2),
                        torch.where(age < 64, peer, groups[6]),
                        torch.where(age >= 64, peer, groups[7])))
    features = torch.cat((inputs, read.view_as(w).flatten(1)), 1)
    activated = (features[:, None] @ encoder).relu().square()
    delta = (activated @ readout).view_as(w)
    return action, retract(w, delta, radius), activated, delta.norm(dim=(1, 2)) / radius.flatten()


def summarize(w, h, scale, encoder, readout):
    # w, h: episode, age, lane, feature. Use uncentered cosines for alignment.
    w = torch.nn.functional.normalize(w.double(), dim=-1)
    t = w[:, :-1]
    flat = t.flatten(0, 2)
    centered = flat - flat.mean(0)
    eig = torch.linalg.eigvalsh(centered.T @ centered)
    h = h.double().flatten(0, 2)
    contribution = h * readout.double().norm(dim=1)
    shares = contribution.square().sum(0)
    shares /= shares.sum()
    out = dict(encoder_weight_fraction=encoder[25:].square().sum()/encoder.square().sum(),
               delta_over_radius=scale.median(), write_cos=(t*w[:, 1:]).sum(-1).mean(),
               initial_cos=(w[:, -1]*w[0, 0]).sum(-1).mean(),
               peer_cos=(t*t.roll(N//2, dims=2)).sum(-1).mean(),
               active_units=(h > 0).double().sum(-1).mean(), top3_energy=shares.topk(3).values.sum(),
               centered_top3_variance=eig[-3:].sum()/eig.sum())
    for lag in range(1, 17):
        out[f"lag_{lag}"] = (t[:, lag:]*t[:, :-lag]).sum(-1).mean()
    return {k: float(v) for k, v in out.items()}


@torch.no_grad()
def main(folder: Path, generations: tuple[int, ...] = (1750, 1830, 2000)):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    objs = [torch.load(folder / f"center_{g}.pt", map_location="cuda", weights_only=True) for g in generations]
    k, m = len(objs), len(MODES)
    n = N*k*m
    bank = torch.stack([o["center"] for o in objs]).repeat_interleave(N, dim=0)
    pop = SquaredPopulation(n, 4, 32)

    age = torch.zeros((), device="cuda", dtype=torch.int32)

    def policy(x):
        action, new, h, scale = intervene(pop.w, pop.encoder, pop.readout, x, pop.units, pop.previous,
                                          pop.radius, pop.initial, age)
        age.add_(1)
        pop.w.copy_(new)
        pop.previous.copy_(action)
        return {"action": action, "activation": h.squeeze(1), "scale": scale}

    graph = RolloutStepGraph(policy, 1, n, (18,), "cuda")
    inputs = np.empty((n, 18), np.float32)
    starts = np.random.default_rng(1).integers(2_140_000_000, 2_147_483_647, (5, N))
    output = dict(generations=generations, modes=MODES, starts=starts)
    w = torch.empty((5, 66, k*N, 124), device="cuda")
    h = torch.empty((5, 65, k*N, 32), device="cuda")
    scale = torch.empty((5, 65, k*N), device="cuda")
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=12,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for horizon, episodes in ((64, 5), (1000, 1)):
            pop.reset(bank.repeat(m, 1))
            age.zero_()
            returns = np.zeros((episodes, m, k, N))
            for ep in range(episodes):
                obs, _ = env.reset(seed=starts[ep].tolist()*(m*k))
                pop.boundary()
                inputs[:, :17], inputs[:, 17] = obs, 0
                if horizon == 64:
                    w[ep, 0].copy_(pop.w[:k*N].flatten(1))
                for t in range(horizon+1):
                    action = graph.step(inputs)
                    if horizon == 64:
                        w[ep, t+1].copy_(pop.w[:k*N].flatten(1))
                        h[ep, t].copy_(graph.outputs["activation"][0, :k*N])
                        scale[ep, t].copy_(graph.outputs["scale"][0, :k*N])
                    if t == horizon:
                        break
                    obs, raw, term, trunc, _ = advance(action)
                    if term.any() or trunc.any() or not np.isfinite(raw).all():
                        raise RuntimeError("Invalid native episode")
                    returns[ep] += raw.reshape(m, k, N)
                    inputs[:, :17], inputs[:, 17] = obs, raw
            output[f"returns_{horizon}"] = returns

    with SummaryWriter(str(folder)) as log:
        for j, g in enumerate(generations):
            lanes = slice(j*N, (j+1)*N)
            stats = summarize(w[:, :, lanes], h[:, :, lanes], scale[:, :, lanes],
                              pop.encoder[j*N], pop.readout[j*N])
            print(g, {name:round(v, 4) for name, v in stats.items()})
            for label, data in (("short64", np.einsum("e,eml->ml", episode_weights(), output["returns_64"][:, :, j])),
                                ("native_first", output["returns_1000"][0, :, j])):
                for mode, r in zip(MODES, data, strict=True):
                    # A donor also acts as a live control. Keep both directions
                    # of each swap in the same cluster when computing the SE.
                    diff = r - data[0]
                    if mode.startswith("peer_"):
                        diff = diff.reshape(2, -1).mean(0)
                    se = diff.std(ddof=1) / np.sqrt(len(diff))
                    print(g, label, mode, round(r.mean(), 2), "paired SE", round(se, 2))
                    stats[f"{label}/{mode}"] = r.mean()
            for name, value in stats.items():
                log.add_scalar(f"weight_read_timing/{name}", value, objs[j]["steps"])
    np.savez(folder / "weight_read_timing.npz", **output)


if __name__ == "__main__":
    tyro.cli(main)
