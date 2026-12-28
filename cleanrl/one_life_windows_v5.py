"""One life, one model of worth, told by stretches of lived pay in which every later act is redone as the present rule (v5: v3 with a switch). Learner of one_life_neural_v5_lives.

carry = 1 is v3; carry = 0 keeps every batch, draw and row the same and passes no later miss back, so the two differ in reach alone. v3 against older agents also
differed in the age of its rows: the newest ``window`` turns are in every batch (Astra). Links between copies of the first row, early in life, are cut too.

For the present rule p = m + noise, in a body without luck, any lived stretch from any past rule gives, with A = q - E_p q,
    q(s_j, a_j) = sum_{k=j..e} (r_k - rho) - sum_{k=j+1..e} A(s_k, a_k) + E_p q(s'_e, .)
Later acts were not p's; each is taken back at its own price, so old rows need no weights. The right side stands still while the left one learns (v5's lesson is a
stretch of one turn). A stretch ends at an episode's end. With g < 1 the same with powers of g.

Why. v1 and v2 sent the slope of the summed miss through both ends; under a rule that moves, 12 lives stayed at -550..100: worth stayed small and acts not yet lived were
overrated. The causal form keeps v5's direction (a landing teaches the turns before it), but one lesson carries news up to ``window`` turns back instead of one.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import one_life_neural_v5_lives as base


@dataclass
class Args(base.Args):
    exp_name: str = "one_life_windows_v5"
    total_timesteps: int = 100000
    save_dir: str = "/var/tmp/oab/lead/one_life_windows_v5"
    carry: float = 1.0
    """1: later misses of a stretch are passed back, 0: none is; each life's own"""
    window: int = 32
    """turns in a stretch; the same for all the lives of a run"""


class Agent(base.Agent):
    def __init__(self, variants, obs_dim, act_dim, device, capture=True):
        self.window = variants[0].window
        if any(v.window != self.window for v in variants) or variants[0].batch_size % self.window:
            raise ValueError("lives side by side must share a window that divides the batch")
        super().__init__(variants, obs_dim, act_dim, device, capture=False)
        self.hyper["carry"] = torch.tensor([[v.carry] for v in variants], device=device)
        if capture:
            self.inbox[:, -1] = 1
            self.launch = base.capture_steps([self.turn], optimizers=[], state_tensors=self.state)[0].replay
            torch.cuda.synchronize()
            self.outbox[:] = 0

    def worth_loss(self, sa, r, sa_next, rho):
        """r: pay, and whether the row is an episode's last. sa_next: s' with four acts of the present rule, in opposite pairs."""
        h, w = self.hyper, self.window
        q, q_next = self.worth(torch.cat([sa, sa_next], 1), learn=True)[..., 0].split([sa.shape[1], sa_next.shape[1]], 1)
        with torch.no_grad():
            delta = r[..., 0] + h["gamma"] * q_next.unflatten(1, (4, -1)).mean(1) - rho - q
            miss, go = delta.unflatten(1, (-1, w)), (1 - r[..., 1]).unflatten(1, (-1, w))
            told, total = [], torch.zeros_like(miss[..., 0])
            for k in range(w - 1, -1, -1):  # the misses still to come, each at the present q
                total = miss[..., k] + h["carry"] * h["gamma"][:, :1] * go[..., k] * total
                told.append(total)
            told = torch.stack(told[::-1], -1).flatten(1)
            target = q + told - q.mean(1, True)
            rho = rho + h["lr_rho"] * delta.mean(1, True)
        return 0.5 * (q - target).square().mean(1), rho, delta, q

    @torch.no_grad()
    def lessons(self):
        n, (U, W), w = self.n.long(), self.split, self.window
        at = (self.draws[(n - 1) % base.CHUNK][0].long() * n) >> 31
        ends = at[..., : at.shape[-1] // w]
        ends = torch.cat([(n - 1).expand(*ends.shape[:2], 1), ends[..., 1:]], -1)
        rows = (ends[..., None] - torch.arange(w - 1, -1, -1, device=n.device)).flatten(2)[:U]
        before, rows = rows < 0, rows.clamp_min(0)
        s, a, sn, y = self.life[self.lives[:, None], rows].split(self.columns, -1)
        last = (((rows + 1) % 1000 == 0) | before).float()  # an episode is 1000 turns, always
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
        return torch.cat([self.norm(s), a], -1), torch.stack([y[..., -1], last], -1), sa_next.contiguous(), self.norm(p[..., : self.columns[0]]), e_actor.contiguous()


if __name__ == "__main__":
    base.Args, base.Agent = Args, Agent
    base.main()
