"""One life whose actor moves by what its acts change, not by how far its weights go (natural v6: the spread of the acts learnt by the same objective). Learner of one_life_landing_v1; only the actor's step differs.

At places lived, let g be the slope of r + g V(landing) in the act of the present rule m. Of all changes d of the rule that the net can issue, the step taken is towards the best of
    E[ step * g d - d^2 / 2 ]
which is the natural step of a rule with Gaussian noise: the change of the acts is what is priced. A second net, ``scout``, is kept near that optimum by Adam, several updates a
turn, from the same places as before; the rule that acts, and that the critic is taught for, follows the scout's weights by a share 1/lag a turn. So Adam only solves the
small least squares problem and no longer chooses the direction of the rule.

Why. On 23 saved lives a change of the acts of rms .03 along g earned +193 and +135 when issued directly at each place, +8 and +17 when Adam moved the shared net along g,
+128 and +95 when the least squares problem was solved by conjugate gradients (update_price/what_the_net_issues.py, which_step_of_the_weights.py).

Set by hand: ``step`` and ``lag`` (their ratio is the speed of the rule), and all that landing_v1 sets. The price has no units of pay, so the speed does not yet follow from the objective.

``price`` = 0 is a control, not the method: the scout is landing_v1's actor, free to go along its own slope by Adam, and the rule that acts is only its running average over ``lag``
turns. What v1 gains over landing_v1 could come from that average alone.

``landing`` = 0: g is q's own slope in the act, so that no body is needed to act. Whether the landing or the step made the gain of v1 is told by this, the last of the four cells.

Corrected here (found by Astra): v1 to v3 clipped the rule's acts at the landing with ``Box``, whose backward pass is made for the descent of the act being learnt. Through acts that
stand still, and with the gain's sign, it let slopes pass where the clipped act cannot move. Here those acts have the slope they really have, 0 beyond the limits.

The speed. For any rule p*, pay of p* less pay of the rule held at turn t is the mean over p*'s places of the worth, by the present rule's own critic, of acting as p* there. So at
each place the life plays rounds with slopes g_t that change as it learns, and a step priced by the change of the acts loses in sum at most
    distance² / (2 rate) + rate/2 * (sum of g_t² and of its products with the slopes not yet answered for),
which is least, if a move is answered for by the critic after ``delay`` turns, near
    rate = distance / sqrt(delay * (sum of g² so far + delay * g² now)).
It has the units of act / pay, falls as the life goes on and needs no length of life. distance = 1, half the range of an act. The true critic, all rows at p*'s places and a net able
to issue any change are assumed there and not given here, so this is a derivation of the form and not a bound for this agent. ``delay`` is still set by hand.
``step`` is unused; ``lag`` is only the time the scout is given to solve in, as the scout's step is rate * lag.

The spread (new in v6). A rule is a mean act and a spread, act = m(s) + spread * z, and the spread was a constant .1 set by hand; acting without it paid +376 and +554 an episode at
episodes 39 and 49 of 16 lives of v5. It is moved by the same objective and price as the mean: the slope of the gain in the spread is E[g z] (g the slope in the issued act, a mean
over joints), and a change of it by c changes the issued acts by c² a joint in the mean square, so its step is rate * E[g z] a turn. Where the claim bends down in the act the spread
shrinks, where it bends up it grows. One spread a life; its sign means nothing, so nothing has to keep it above 0. ``spread`` = 0 holds it: the control. This is worth in pay only:
what a spread teaches the later rule is NOT priced, so a life may stop trying things too soon.

``delay`` = 0: the rate is step / lag, fixed. The lives of v2 at 2e-4 ended higher than those with the speed out of the regret.

Guesses fixed before running (lead, 28 Dec), 100 episodes from birth: at the fixed rate, a learnt spread beats the held one in total pay, mean of both windows (55%); it is under .03 by
episode 50 (65%); pay over the last ten episodes higher by over 200 (50%).

With ``origin`` given a saved life is taken up at a checkpoint, as in one_life_landing_fork_v1, else the life starts at birth.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import one_life_landing_fork_v1 as fork
from cleanrl import one_life_landing_v1 as landing_v1
from cleanrl import one_life_neural_v5_lives as base


@dataclass
class Args(fork.Args):
    exp_name: str = "one_life_natural_v6"
    save_dir: str = "/var/tmp/oab/lead/one_life_natural_v6"
    total_timesteps: int = 100000
    step: float = 0.02
    """change of an act for a unit of slope, as the scout has it"""
    delay: float = 1000.0
    """turns until the critic answers for a move of the rule"""
    spread: int = 1
    """1: the spread of the acts is learnt, from act_std; 0: held there"""
    price: int = 1
    """0: the control above"""
    lag: float = 100.0
    """turns in which the rule goes most of the way to where the scout stands"""


def natural(parent):
    class Agent(parent):
        def __init__(self, variants, obs_dim, act_dim, device):
            self.share = torch.tensor([[v.landing] for v in variants], device=device)
            super().__init__(variants, obs_dim, act_dim, device, capture=False)
            D, args, get = len(variants), self.args, lambda k: [getattr(v, k) for v in variants]
            scouts = [base.ActorNet(obs_dim, act_dim, v.act_width).to(device) for v in variants]
            for scout, (_, actor) in zip(scouts, self.modules):
                scout.load_state_dict(actor.state_dict())
            self.scout = base.FlatNet(scouts, get("lr_act"), [(0.9, 0.999)] * D, [0.0] * D, get("max_grad_norm"), self.split[1], args.total_timesteps, args.batch_size)
            self.step, self.follow = (torch.tensor([f(v) for v in variants], device=device) for f in (lambda v: v.step, lambda v: 1 / v.lag))
            self.price = torch.tensor([[[float(v.price)]] for v in variants], device=device)
            self.delay, self.lag = (torch.tensor([float(getattr(v, k)) for v in variants], device=device) for k in ("delay", "lag"))
            self.slopes = torch.zeros(D, 2, device=device)  # sum of the turns' mean g² so far, and the present turn's
            self.push = torch.zeros(D, args.batch_size, act_dim, device=device, requires_grad=True)
            self.learns = torch.tensor([[float(v.spread)] for v in variants], device=device)
            self.fixed = torch.tensor([v.step if v.delay == 0 else 0.0 for v in variants], device=device)
            self.state += [*self.scout.state, self.slopes, self.hyper["act_std"]]
            if args.compile:
                self.scout_step = torch.compile(self.scout_step, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
            self.inbox[:, -1] = 1
            self.launch = base.capture_steps([self.turn], optimizers=[], state_tensors=self.state)[0].replay
            torch.cuda.synchronize()
            self.outbox[:] = 0

        def gain(self, s, e, push, scouted):
            """Worth of the present rule's acts, moved by push: r + g V(landing), or q itself."""
            x = self.norm(s)
            m = torch.where(self.price > 0, base.Box.apply(self.actor(x)), scouted).detach()
            u = (m + push + e).clamp(-1.0, 1.0)
            own = self.worth(torch.cat([x, u], -1))[..., 0]
            y = self.body(torch.cat([x, u], -1)) * self.y_std[:, None] + self.y_mean[:, None]
            landed, e = self.norm(s + y[..., :-1]), e.roll(1, 1)
            after = self.actor(landed).clamp(-1.0, 1.0)
            later = sum(self.worth(torch.cat([landed, (after + z).clamp(-1.0, 1.0)], -1))[..., 0] for z in (e, -e)) / 2
            return (self.share * (y[..., -1] + self.hyper["gamma"] * later) + (1 - self.share) * own).sum(), m

        def scout_step(self, s, e, z, step):
            """Slope of the priced loss in the scout's outputs, the slope of the gain in the spread, and the mean g²."""
            scouted = base.Box.apply(self.scout(self.norm(s), learn=True))
            gain, m = self.gain(s, e, self.push, scouted.detach())
            g = torch.autograd.grad(gain, self.push)[0]
            d = scouted - m  # 0 without the price, so that only the slope is left
            loss = (0.5 * d.square() - step[:, None, None] * g * d).sum(-1).mean(1).sum()
            return torch.autograd.grad(loss, self.scout.out)[0], (g * z).mean((1, 2)), g.square().mean((1, 2))

        def turn(self):
            self.packet.copy_(self.host_row, non_blocking=True)
            self.life.index_copy_(1, self.n.long() - 1, self.row[:, None])
            sa, r, sa_next, places, noise, told = self.lessons()
            seen, far, rho, (U, W) = [], [], self.rho, self.split
            for u in range(U):
                on = None if all(v.u_q > u for v in self.variants) else self.on_q[u]
                dy, new, *x = self.worth_step(sa[u], r[u], sa_next[u], rho)
                self.worth.adam(dy, u, on)
                self.body.adam(self.body_step(sa[u], told[u]), u, on)
                rho = new if on is None else torch.where(on[:, None] > 0, new, rho)
                seen.append(x)
            self.rho.copy_(rho)
            total, now = self.slopes.unbind(1)
            step, now = self.lag / (self.delay * (total + self.delay * now)).sqrt().clamp_min(1e-12), 0
            step = torch.where(self.fixed > 0, self.fixed, torch.where(self.n > 1, step, 0.0))  # no slope has been seen before the first turn
            std, z = self.hyper["act_std"], self.row_noise[(self.n.long() - 1) % base.CHUNK][0][U:]
            for u in range(W):
                dy, d, size = self.scout_step(places[u], noise[u], z[u].contiguous(), step)
                now = now + size / W
                self.scout.adam(dy, u, None if all(v.u_act > u for v in self.variants) else self.on_act[u])
                far.append(d)
            with torch.no_grad():
                std.add_(self.learns * self.follow[:, None] * step[:, None] * torch.stack(far).mean(0)[:, None])
                self.slopes.copy_(torch.stack([total + now, now], 1))
                for mine, theirs in ((self.actor.P, self.scout.P), (self.actor.F, self.scout.F)):
                    mine.add_(self.follow[:, None] * (theirs - mine))
            act = self.choose()
            self.publish(grid=(1, 1, 1), block=(1, 1, 1), args=[act.contiguous(), self.n, self.host_act, act.numel()])
            self.sums.add_(self.measure(*(torch.stack(x) for x in zip(*seen)), std.abs().expand(-1, W)))  # in the place of the gradient norm: the spread

        def take_up(self, stats):
            told = super().take_up(stats)
            self.scout.P.copy_(self.actor.P)
            self.scout.sync()
            return told

    return Agent


if __name__ == "__main__":
    if any("origin=" in a for a in sys.argv):
        fork.Args, fork.Agent = Args, natural(fork.Agent)
        fork.main()
    else:
        base.Args, base.Agent = Args, natural(landing_v1.Agent)
        base.main()
