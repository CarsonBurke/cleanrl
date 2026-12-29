"""One life whose actor reads the worth of an act where the act lands (landing v1). Learner of one_life_windows_v3, critic unchanged; only the actor's slope differs.

    critic:  rho + q(s, a) = r + q(s', m(s')) and later misses, on lived rows alone, as in windows_v3
    body:    (s, a) -> s' - s and r, the mean of one turn, on the critic's own rows
    actor:   climbs r(s, u) + g E q(s1, m(s1) + noise), s1 = s + the body's change, u = m(s) + noise

For a true q this is the slope of q(s, u). For a learnt one it is not: rows teach q across the acts only within the act noise, a small part of its loss, while one turn
of the body is learnt almost exactly and worth is taught over the whole spread of places. On 23 saved lives a step of the rule by the slope through the landing was worth
1.8 to 2 times the step by q's own (update_price/slope_by_landing.py).

v1-v4 of one_life_neural also climbed pay plus worth through a body, and flattened. There the critic itself was taught by the body's forecasts; here no forecast teaches it.
Set by hand, as before: act_std, learning rates, update counts, widths, batch, window. The body's updates and rate are the critic's.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import one_life_neural_v5_lives as base
from cleanrl import one_life_windows_v3 as windows


class BodyNet(torch.nn.Module):
    """(s, a) -> (s' - s, r), all in the spreads of the life so far"""

    def __init__(self, obs_dim: int, act_dim: int, width: int):
        super().__init__()
        self.net = base.make_mlp(obs_dim + act_dim, (width, width, width), obs_dim + 1, zero_last=True)


@dataclass
class Args(windows.Args):
    exp_name: str = "one_life_landing_v1"
    save_dir: str = "/var/tmp/oab/lead/one_life_landing_v1"
    window: int = 1


class Agent(windows.Agent):
    def __init__(self, variants, obs_dim, act_dim, device, capture=True):
        super().__init__(variants, obs_dim, act_dim, device, capture=False)
        bodies, get = [], lambda k: [getattr(v, k) for v in variants]
        for v in variants:  # critic, actor and draws stay those of windows_v3
            torch.manual_seed(v.seed + 200)
            bodies.append(BodyNet(obs_dim, act_dim, v.q_width).to(device))
        D, args = len(variants), self.args
        self.body = base.FlatNet(bodies, get("lr_q"), [(0.9, 0.999)] * D, [0.0] * D, get("max_grad_norm"), self.split[0], args.total_timesteps, args.batch_size)
        self.state += self.body.state
        if args.compile:
            self.body_step = torch.compile(self.body_step, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        if capture:
            self.inbox[:, -1] = 1
            self.launch = base.capture_steps([self.turn], optimizers=[], state_tensors=self.state)[0].replay
            torch.cuda.synchronize()
            self.outbox[:] = 0

    @torch.no_grad()
    def lessons(self):
        """As windows_v3, with the actor's places as they are, and the body's answers for the critic's rows last."""
        n, (U, W), w = self.n.long(), self.split, self.window
        at = (self.draws[(n - 1) % base.CHUNK][0].long() * n) >> 31
        ends = at[..., : at.shape[-1] // w]
        ends = torch.cat([(n - 1).expand(*ends.shape[:2], 1), ends[..., 1:]], -1)
        rows = (ends[..., None] - torch.arange(w - 1, -1, -1, device=n.device)).clamp_min(0).flatten(2)[:U]
        s, a, sn, y = self.life[self.lives[:, None], rows].split(self.columns, -1)
        last = ((rows + 1) % 1000 == 0).float()  # an episode is 1000 turns, always
        at = torch.cat([(n - 1).expand(W, at.shape[1], 1), at[U:, :, 1:]], -1)
        places = self.life[self.lives[:, None], at][..., : self.columns[0]]
        e, e_actor = (self.hyper["act_std"][..., None] * self.row_noise[(n - 1) % base.CHUNK][0]).split([U, W])
        sn, e = self.norm(sn.transpose(0, 1).flatten(1, 2)), e.transpose(0, 1)  # lives, updates, rows, acts
        m = self.actor(sn).clamp(-1.0, 1.0).unflatten(1, (U, -1))
        sn = sn.unflatten(1, (U, -1))
        e = torch.stack([e, -e, e.roll(1, 2), -e.roll(1, 2)], 2)
        acts = (m[:, :, None] + e).clamp(-1.0, 1.0)
        sa_next = torch.cat([sn[:, :, None].expand(-1, -1, 4, -1, -1), acts], -1).flatten(2, 3).transpose(0, 1)
        told = (y - self.y_mean[:, None]) / self.y_std[:, None]
        return torch.cat([self.norm(s), a], -1), torch.stack([y[..., -1], last], -1), sa_next.contiguous(), places.contiguous(), e_actor.contiguous(), told

    def body_step(self, sa, told):
        miss = self.body(sa, learn=True) - told
        return torch.autograd.grad(0.5 * miss.square().sum(-1).mean(1).sum(), self.body.out)[0]

    def actor_loss(self, s, e):
        x = self.norm(s)
        y = self.body(torch.cat([x, self.rule(x, e, learn=True)], -1)) * self.y_std[:, None] + self.y_mean[:, None]
        landed = self.norm(s + y[..., :-1])
        e = e.roll(1, 1)
        later = sum(self.worth(torch.cat([landed, self.rule(landed, z)], -1))[..., 0] for z in (e, -e)) / 2
        return -(y[..., -1] + self.hyper["gamma"] * later).mean(1)

    def turn(self):
        self.packet.copy_(self.host_row, non_blocking=True)
        self.life.index_copy_(1, self.n.long() - 1, self.row[:, None])
        sa, r, sa_next, places, noise, told = self.lessons()
        seen, rho, (U, W) = [], self.rho, self.split
        for u in range(U):
            on = None if all(v.u_q > u for v in self.variants) else self.on_q[u]
            dy, new, *x = self.worth_step(sa[u], r[u], sa_next[u], rho)
            self.worth.adam(dy, u, on)
            self.body.adam(self.body_step(sa[u], told[u]), u, on)
            rho = new if on is None else torch.where(on[:, None] > 0, new, rho)
            seen.append(x)
        self.rho.copy_(rho)
        for u in range(W):
            self.actor.adam(self.actor_step(places[u], noise[u]), u, None if all(v.u_act > u for v in self.variants) else self.on_act[u])
        act = self.choose()
        self.publish(grid=(1, 1, 1), block=(1, 1, 1), args=[act.contiguous(), self.n, self.host_act, act.numel()])
        self.sums.add_(self.measure(*(torch.stack(x) for x in zip(*seen)), self.actor.norm))


if __name__ == "__main__":
    base.Args, base.Agent = Args, Agent
    base.main()
