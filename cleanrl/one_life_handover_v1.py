"""A measurement, not a method: is the worth of trying in what a learner takes from the rows?

A stuck life is replayed exactly from its seed. For ``donor_episodes`` whole episodes from episode ``donor_from`` on, the acts issued are a saved donor rule's, with the life's
own size of noise. The life's learner is left as it is and learns every turn from the rows really lived, before, during and after. Then it acts alone to the end of the life.
Or (``reborn``) nobody steps in, and at the fork the nets named start again from newborn weights while every row lived is kept: is a life held where it is by its weights or by
its rows? What it earns alone afterwards, less what the untouched life earns, is what those rows were worth to this learner. Up to the fork a life must repeat the saved one to the bit.

--learner v5: one_life_neural_v5_lives; --learner windows: one_life_windows_v5 (carry, window).
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import one_life_neural_v5_lives as base
from cleanrl import one_life_windows_v5 as windows

EPISODE = 1000


@dataclass
class Args(windows.Args):
    exp_name: str = "one_life_handover_v1"
    save_dir: str = "/var/tmp/oab/lead/one_life_handover_v1"
    learner: str = "v5"
    donor: str = ""
    """checkpoint of the donor's rule, or birth: the rule this very life began with"""
    donor_from: int = 50
    donor_episodes: int = 0
    donor_turns: int = 1000
    """turns of each of those episodes, from its start, that the donor acts"""
    donor_std: float = -1.0
    """noise of the donor's acts; below 0: the life's own"""
    reborn: str = ""
    """both, actor or worth: what starts again at the end of episode donor_from - 1, its Adam too"""
    reborn_seed: int = 1


class Donor:
    """A saved rule on the host, for one state at a time."""

    def __init__(self, v, obs_dim, act_dim):
        self.size, self.rng = v.act_std if v.donor_std < 0 else v.donor_std, np.random.default_rng(v.seed + 200)
        if v.donor == "birth":  # as in Agent.__init__ and first_act: before any row, norms are 0 and 1
            with torch.random.fork_rng():
                torch.manual_seed(v.seed)
                base.WorthNet(obs_dim, act_dim, v.q_width)
                self.net = base.ActorNet(obs_dim, act_dim, v.act_width)
            self.mean, self.std = torch.zeros(obs_dim), torch.ones(obs_dim)
            return
        kept = torch.load(v.donor, map_location="cpu", weights_only=False)
        self.net = base.ActorNet(obs_dim, act_dim, kept["args"]["act_width"])
        self.net.load_state_dict(kept["actor"])
        self.mean, self.std = kept["obs_mean"], kept["obs_std"]

    @torch.no_grad()
    def __call__(self, s):
        m = self.net(torch.from_numpy(s.copy())[None], self.mean, self.std)[0].numpy()
        return np.clip(m + self.size * self.rng.standard_normal(m.shape, dtype=np.float32), -1.0, 1.0)


def handed(parent):
    class Agent(parent):
        def __init__(self, variants, obs_dim, act_dim, *rest, **kinds):
            if len({v.learner for v in variants}) > 1:
                raise ValueError("lives side by side must share a learner")
            super().__init__(variants, obs_dim, act_dim, *rest, **kinds)
            self.donors = [Donor(v, obs_dim, act_dim) if v.donor_episodes else None for v in variants]
            start = sum(self.columns)
            self.reached = self.inbox[:, start : start + self.columns[0]]  # where the next act is taken

        @torch.no_grad()
        def bear(self, d, v):
            """New weights and an empty Adam for life d. Between two turns' graphs, in place."""
            torch.cuda.synchronize()
            torch.manual_seed(v.reborn_seed)
            O, A = self.columns[:2]
            new = base.WorthNet(O, A, v.q_width), base.ActorNet(O, A, v.act_width)
            for name, flat, old, net in zip(("worth", "actor"), (self.worth, self.actor), self.modules[d], new):
                if v.reborn in ("both", name):
                    for p, q in zip(old.parameters(), net.parameters()):
                        p.copy_(q)
                    flat.sync()
                    mine = slice(d * flat.group, (d + 1) * flat.group)
                    for x in (flat.M, flat.V, flat.steps):
                        x[mine] = 0
            if v.reborn != "actor":
                self.rho[d] = 0
            torch.cuda.synchronize()

        def act(self):
            acts, (ep, turn) = super().act(), divmod(self.turn_count, EPISODE)
            for d, v in enumerate(self.variants):
                if v.reborn and (ep, turn) == (v.donor_from, 0):
                    self.bear(d, v)
            for d, (v, donor) in enumerate(zip(self.variants, self.donors)):
                if donor and 0 <= ep - v.donor_from < v.donor_episodes and turn < v.donor_turns:
                    acts[d] = donor(self.reached[d])
            return acts

    return Agent


if __name__ == "__main__":
    base.Args = Args
    parents = {"v5": base.Agent, "windows": windows.Agent}
    base.Agent = lambda variants, *rest, **kinds: handed(parents[variants[0].learner])(variants, *rest, **kinds)
    base.main()
