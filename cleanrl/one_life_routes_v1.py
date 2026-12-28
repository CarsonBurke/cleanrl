"""A diagnosis, not a method: by which route do the rows on the back keep a stuck life from running upright?

A stuck life (one_life_neural_v5_lives) is replayed exactly and from episode ``donor_from`` on one or more routes are shut, by a hand-made split into upright and back that no agent
of ours may use:
cut:    a fall teaches as though the body had stayed where it was: the worth of the back no longer enters the lessons of upright turns.
up_act: the actor is taught at upright places alone, so its slopes on the back no longer move the weights it shares.
up_q:   the critic is taught on upright turns alone.
Nobody steps in and no act is supplied. If shutting a route lets upright running grow out of the life's own turns, that route was what held it.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import one_life_handover_v1 as handover
from cleanrl import one_life_neural_v5_lives as base

FLAGS = ("cut", "up_act", "up_q")


@dataclass
class Args(handover.Args):
    exp_name: str = "one_life_routes_v1"
    save_dir: str = "/var/tmp/oab/lead/one_life_handover_v1"
    cut: bool = False
    up_act: bool = False
    up_q: bool = False


class Agent(base.Agent):
    def __init__(self, variants, obs_dim, act_dim, device, capture=True):
        self.shut = torch.zeros(len(FLAGS), len(variants), dtype=torch.bool, device=device)
        self.clock = torch.arange(variants[0].total_timesteps, device=device)
        super().__init__(variants, obs_dim, act_dim, device, capture)

    @torch.no_grad()
    def lessons(self):
        """v5's, with the rows of a shut route drawn from the upright ones."""
        n, (U, W), (cut, up_act, up_q) = self.n.long(), self.split, self.shut
        k = (n - 1) % base.CHUNK
        draws = self.draws[k][0].long()  # updates, lives, batch
        at = (draws * n) >> 31
        at = torch.cat([(n - 1).expand(*at.shape[:2], 1), at[..., 1:]], -1)
        upto = ((self.life[..., 1].cos() >= 0) & (self.clock < n)).long().cumsum(1)  # upright rows up to each
        many = upto[:, -1]
        rank = (draws * many[:, None]) >> 31
        rank = torch.cat([(many[:, None] - 1).expand(rank.shape[0], -1, 1), rank[..., 1:]], -1).clamp_min(0)
        up = torch.searchsorted(upto, rank.transpose(0, 1).flatten(1).contiguous(), right=True).clamp_max(self.clock.shape[0] - 1)
        up = up.unflatten(1, (rank.shape[0], -1)).transpose(0, 1)
        only = torch.cat([up_q.expand(U, -1), up_act.expand(W, -1)])[..., None]
        w, p = self.life[self.lives[:, None], torch.where(only, up, at)].split([U, W])
        s, a, sn, y = w.split(self.columns, -1)
        fell = cut[:, None, None] & (s[..., 1:2].cos() >= 0) & (sn[..., 1:2].cos() < 0)
        sn = torch.where(fell, s, sn)
        noise = self.hyper["act_std"][..., None] * self.row_noise[k][0]
        e, e_actor = noise.split([U, W])
        sn, e = (x.transpose(0, 1).flatten(1, 2) for x in (self.norm(sn), e))
        sa_next = torch.cat([sn, self.rule(sn, e)], -1).unflatten(1, (U, -1)).transpose(0, 1)
        return torch.cat([self.norm(s), a], -1), y[..., -1], sa_next.contiguous(), self.norm(p[..., : self.columns[0]]), e_actor.contiguous()

    def act(self):
        acts = super().act()
        for d, v in enumerate(self.variants):
            if self.turn_count == v.donor_from * handover.EPISODE:
                torch.cuda.synchronize()
                self.shut[:, d] = torch.tensor([getattr(v, f) for f in FLAGS], device=self.shut.device)
                torch.cuda.synchronize()
        return acts


if __name__ == "__main__":
    base.Args, base.Agent = Args, Agent
    base.main()
