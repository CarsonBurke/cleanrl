"""One life, one model of worth, told by lived stretches whose reach follows from the critic's own errors (v4). Learner of one_life_neural_v5_lives.

As v3: in a body without luck any lived stretch gives, with A = q - E_p q at the present rule p,
    q(s_j, a_j) = sum_{k>=j} (r_k - rho) - sum_{k>j} A(s_k, a_k) + E_p q(end, .)
v3 trusted all of a stretch alike. Its miss there is exactly (error of the worth at the end) - (errors of the A's on the way). If those have second moments P and
B_k = b |a_k - m(s_k)|^2 and go their own ways, the least-squares told value passes later misses back through
    l_k = P / (P + B_k + g^2 R_{k+1}),   R_k = P (1 - l_k),   R_end = P           (Astra)
so an act far from what the rule would do now ends the reach by itself. P and b are read off the critic's own misses: over a whole stretch the square of the
summed miss is 2P + b sum |a - m|^2, a line, fitted as life goes on with rho's rate. No length is chosen; ``window`` is only what one batch can hold.
Assumed, not shown: errors at different turns go their own ways, slope errors are alike in every direction, misses on replayed rows tell the size of errors.
Set by hand still: gamma, the act noise, rates, widths.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import one_life_neural_v5_lives as base


@dataclass
class Args(base.Args):
    exp_name: str = "one_life_windows_v4"
    total_timesteps: int = 100000
    save_dir: str = "/var/tmp/oab/lead/one_life_windows_v4"
    window: int = 32
    """turns a batch holds in a row; the same for all the lives of a run"""


class Agent(base.Agent):
    def __init__(self, variants, obs_dim, act_dim, device, capture=True):
        self.window = variants[0].window
        if any(v.window != self.window for v in variants) or variants[0].batch_size % self.window:
            raise ValueError("lives side by side must share a window that divides the batch")
        super().__init__(variants, obs_dim, act_dim, device, capture=False)
        self.law = torch.zeros(len(variants), 7, device=device)  # running means of 1, x, y, xx, xy for the line y = 2P + b x; then P and b
        self.state.append(self.law)
        if capture:
            self.inbox[:, -1] = 1
            self.launch = base.capture_steps([self.turn], optimizers=[], state_tensors=self.state)[0].replay
            torch.cuda.synchronize()
            self.outbox[:] = 0

    def worth_loss(self, sa, r, sa_next, rho, law):
        """r: pay, whether the row is an episode's last, |a - m|^2. sa_next: s' with four acts of the present rule, in opposite pairs."""
        h, w = self.hyper, self.window
        q, q_next = self.worth(torch.cat([sa, sa_next], 1), learn=True)[..., 0].split([sa.shape[1], sa_next.shape[1]], 1)
        with torch.no_grad():
            delta = r[..., 0] + h["gamma"] * q_next.unflatten(1, (4, -1)).mean(1) - rho - q
            miss, go = delta.unflatten(1, (-1, w)), (1 - r[..., 1]).unflatten(1, (-1, w))
            off = r[..., 2].unflatten(1, (-1, w))
            whole = go[..., :-1].amin(-1)  # stretches within one episode
            x, y = off.sum(-1), miss.sum(-1).square()
            seen = (torch.stack([torch.ones_like(x), x, y, x * x, x * y], -1) * whole[..., None]).mean(1)
            law = law[:, :5] + h["lr_rho"] * (seen - law[:, :5])
            one, mx, my, mxx, mxy = (law / law[:, :1].clamp_min(1e-12)).unbind(1)
            b = ((mxy - mx * my) / (mxx - mx * mx).clamp_min(1e-9)).clamp_min(0.0)
            P = (0.5 * (my - b * mx)).clamp_min(1e-9)
            law = torch.cat([law, torch.stack([P, b], 1)], 1)
            P, b, g2 = P[:, None], b[:, None], h["gamma"][:, :1] ** 2
            told, total, R = [], torch.zeros_like(miss[..., 0]), P.expand_as(miss[..., 0])
            for k in range(w - 1, -1, -1):  # total: the miss told to row k; what it passes on is weighed by l
                R = torch.where(go[..., k] > 0, R, P)
                full = miss[..., k] + h["gamma"][:, :1] * go[..., k] * total
                told.append(full)
                l = P / (P + b * off[..., k] + g2 * R)
                total, R = l * full, P * (1 - l)
            told = torch.stack(told[::-1], -1).flatten(1)
            target = q + told - q.mean(1, True)
            rho = rho + h["lr_rho"] * delta.mean(1, True)
        return 0.5 * (q - target).square().mean(1), rho, law, delta, q

    @torch.no_grad()
    def lessons(self):
        n, (U, W), w = self.n.long(), self.split, self.window
        at = (self.draws[(n - 1) % base.CHUNK][0].long() * n) >> 31
        ends = at[..., : at.shape[-1] // w]
        ends = torch.cat([(n - 1).expand(*ends.shape[:2], 1), ends[..., 1:]], -1)
        rows = (ends[..., None] - torch.arange(w - 1, -1, -1, device=n.device)).clamp_min(0).flatten(2)[:U]
        s, a, sn, y = self.life[self.lives[:, None], rows].split(self.columns, -1)
        last = ((rows + 1) % 1000 == 0).float()  # an episode is 1000 turns, always
        at = torch.cat([(n - 1).expand(W, at.shape[1], 1), at[U:, :, 1:]], -1)
        p = self.life[self.lives[:, None], at]
        e_actor = (self.hyper["act_std"][..., None] * self.row_noise[(n - 1) % base.CHUNK][0])[U:]
        sn = self.norm(sn.transpose(0, 1).flatten(1, 2))
        now = self.actor(self.norm(s).transpose(0, 1).flatten(1, 2)).clamp(-1.0, 1.0).unflatten(1, (U, -1)).transpose(0, 1)
        off = (a - now).square().sum(-1)
        e = (self.hyper["act_std"][..., None] * self.row_noise[(n - 1) % base.CHUNK][0])[:U].transpose(0, 1)  # lives, updates, rows, acts
        m = self.actor(sn).clamp(-1.0, 1.0).unflatten(1, (U, -1))
        sn = sn.unflatten(1, (U, -1))
        e = torch.stack([e, -e, e.roll(1, 2), -e.roll(1, 2)], 2)
        acts = (m[:, :, None] + e).clamp(-1.0, 1.0)
        sa_next = torch.cat([sn[:, :, None].expand(-1, -1, 4, -1, -1), acts], -1).flatten(2, 3).transpose(0, 1)
        return torch.cat([self.norm(s), a], -1), torch.stack([y[..., -1], last, off], -1), sa_next.contiguous(), self.norm(p[..., : self.columns[0]]), e_actor.contiguous()

    def worth_step(self, *lesson):
        loss, rho, law, delta, q = self.worth_loss(*lesson)
        return torch.autograd.grad(loss.sum(), self.worth.out)[0], rho, law, delta, q.detach()

    def turn(self):
        """As in the base, carrying the law of the misses beside rho. All lives make the same number of updates."""
        self.packet.copy_(self.host_row, non_blocking=True)
        self.life.index_copy_(1, self.n.long() - 1, self.row[:, None])
        sa, r, sa_next, s_actor, noise = self.lessons()
        seen, rho, law = [], self.rho, self.law
        for u in range(self.split[0]):
            dy, rho, law, *x = self.worth_step(sa[u], r[u], sa_next[u], rho, law)
            self.worth.adam(dy, u)
            seen.append(x)
        self.rho.copy_(rho)
        self.law.copy_(law)
        for u in range(self.split[1]):
            self.actor.adam(self.actor_step(s_actor[u], noise[u]), u)
        act = self.choose()
        self.publish(grid=(1, 1, 1), block=(1, 1, 1), args=[act.contiguous(), self.n, self.host_act, act.numel()])
        self.sums.add_(self.measure(*(torch.stack(x) for x in zip(*seen)), self.actor.norm))


class Record(base.Record):
    def episode(self, t, *rest):
        super().episode(t, *rest)
        law, g = self.agent.law[self.d].tolist(), self.args.gamma
        P, b, near = law[5], law[6], 6 * self.args.act_std**2
        R = P
        for _ in range(200):
            l = P / (P + b * near + g * g * R)
            R = P * (1 - l)
        for k, v in {"law/P": P, "law/b": b, "law/passed_on_near_the_rule": l, "law/mean_departure_a_turn": law[1] / max(law[0], 1e-12) / self.agent.window}.items():
            self.writer.add_scalar(k, v, t)
        print(f"{self.tag}   law P={P:.2f} b={b:.3f} pass near={l:.3f} departure={law[1] / max(law[0], 1e-12) / self.agent.window:.3f}", flush=True)


if __name__ == "__main__":
    base.Args, base.Agent, base.Record = Args, Agent, Record
    base.main()
