"""One life, one model of worth, taught by the equation itself over stretches of lived turns (v2). Learner of one_life_neural_v5_lives, another critic lesson.

For the present rule p = m + noise, in a body without luck, with no discount and for ANY lived act a, whoever chose it:
    r_j - rho + E_p q(s'_j, .) - q(s_j, a_j) = 0
v1 took q(s', m(s')) for the landing. No turn is ever lived at m itself, only near it, so nothing checked that number: it was told +.3 a turn while living -.5,
and all 8 lives stayed at -500. Here the landing is worth the mean over acts as they are really drawn, four of them in opposite pairs, so no act part can hide there.
v5 holds the landing's worth fixed and squares single turns. Here the miss is summed over ``window`` turns in a row, then squared, and the slope goes through both ends:
the landing carries no luck, so this is the true slope of the miss, and old rows need no reweighting.

Why. On four saved lives, 17,000 turns of a held rule: misses summed over 32 turns gave act slopes that raise real pay in 4 of 4, single turns in 0 of 4
(SECOND_AGENT.md, "One equation for any lived row"). Open: whether that survives a rule that moves every turn. window=1 is the control.
A stretch over an episode's end is still right: each of its turns is.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import one_life_neural_v5_lives as base


@dataclass
class Args(base.Args):
    exp_name: str = "one_life_windows_v2"
    total_timesteps: int = 100000
    save_dir: str = "/var/tmp/oab/lead/one_life_windows_v2"
    window: int = 32
    """turns whose misses are summed before the square; the same for all the lives of a run"""


class Agent(base.Agent):
    def __init__(self, variants, obs_dim, act_dim, device, capture=True):
        self.window = variants[0].window
        if any(v.window != self.window for v in variants) or variants[0].batch_size % self.window:
            raise ValueError("lives side by side must share a window that divides the batch")
        super().__init__(variants, obs_dim, act_dim, device, capture=False)
        a, D = variants[0], len(variants)
        get = lambda k: [getattr(v, k) for v in variants]
        # a gradient for both ends of a turn: the rows learnt from are (s, a) and (s', four acts there)
        self.worth = base.FlatNet([w for w, _ in self.modules], get("lr_q"), [(0.0, 0.999)] * D, [0.0] * D, get("max_grad_norm"), self.split[0], a.total_timesteps, 5 * a.batch_size)
        self.state = [*self.worth.state, *self.actor.state, self.rho, self.packet, self.life, self.sums]
        if capture:
            self.inbox[:, -1] = 1
            self.launch = base.capture_steps([self.turn], optimizers=[], state_tensors=self.state)[0].replay
            torch.cuda.synchronize()
            self.outbox[:] = 0

    def worth_loss(self, sa, r, sa_next, rho):
        h = self.hyper
        q, q_next = self.worth(torch.cat([sa, sa_next], 1), learn=True)[..., 0].split([sa.shape[1], sa_next.shape[1]], 1)
        q_next = q_next.unflatten(1, (4, -1)).mean(1)
        delta = r + h["gamma"] * q_next - rho - q
        loss = 0.5 * delta.unflatten(1, (-1, self.window)).sum(-1).square().mean(1) / self.window
        return loss, rho + h["lr_rho"] * delta.detach().mean(1, True), delta.detach(), q

    @torch.no_grad()
    def lessons(self):
        n, (U, W), w = self.n.long(), self.split, self.window
        at = (self.draws[(n - 1) % base.CHUNK][0].long() * n) >> 31
        ends = at[..., : at.shape[-1] // w]
        ends = torch.cat([(n - 1).expand(*ends.shape[:2], 1), ends[..., 1:]], -1)
        rows = (ends[..., None] - torch.arange(w - 1, -1, -1, device=n.device)).clamp_min(0).flatten(2)[:U]
        s, a, sn, y = self.life[self.lives[:, None], rows].split(self.columns, -1)
        at = torch.cat([(n - 1).expand(W, at.shape[1], 1), at[U:, :, 1:]], -1)
        p = self.life[self.lives[:, None], at]
        e_actor = (self.hyper["act_std"][..., None] * self.row_noise[(n - 1) % base.CHUNK][0])[U:]
        sn = self.norm(sn.transpose(0, 1).flatten(1, 2))
        e = (self.hyper["act_std"][..., None] * self.row_noise[(n - 1) % base.CHUNK][0])[:U].transpose(0, 1)  # lives, updates, rows, acts
        m = self.actor(sn).clamp(-1.0, 1.0).unflatten(1, (U, -1))
        sn = sn.unflatten(1, (U, -1))
        e = torch.stack([e, -e, e.roll(1, 2), -e.roll(1, 2)], 2)
        acts = (m[:, :, None] + e).clamp(-1.0, 1.0)
        sa_next = torch.cat([sn[:, :, None].expand(-1, -1, 4, -1, -1), acts], -1).flatten(2, 3).transpose(0, 1)
        return torch.cat([self.norm(s), a], -1), y[..., -1], sa_next.contiguous(), self.norm(p[..., : self.columns[0]]), e_actor.contiguous()


if __name__ == "__main__":
    base.Args, base.Agent = Args, Agent
    base.main()
