"""How far can a want go on, from the recorded steps alone, without leaving what was lived? UNFINISHED: stopped after six of ten sets. See "The ring" in RESULTS.md.

A walk takes recorded steps. After a step it may go on from any recorded state that lies near the one it reached, in the network's state code; that is a jump. The want's coordinate moves by the recorded changes and by the jumps, angles counted the
short way round. So a want can go on for ever only on a loop that gains something each time, and up and down along a joint gains nothing. Gap: the widest jump on the best such loop, in median lengths of one lived step in the same code. No loop: inf.
"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/practice_critic", "benchmarks/practice_updates"]
from learn import FORK, OUT  # noqa: E402
from measure import Selves  # noqa: E402

COORDS, STEPS, WIDEST = 17, 3000, 16.0


class Lived:
    """Recorded steps of whole episodes as places to walk. rows: the replay's own (25 sensed | 6 action | 25 next | 17 change | pay | not done)."""

    def __init__(self, rows, kept, encoder, size=1000):
        self.kept = torch.from_numpy(np.asarray(kept)).cuda()
        code = encoder.encoder.cuda()
        x = torch.from_numpy(rows).cuda()
        with torch.no_grad():
            here, there = (torch.cat([code.zs(part) for part in x[:, a : a + 25].split(20000)]) for a in (0, 31))
        here, there = here[self.kept], there[self.kept]
        x = x[self.kept].double()
        self.step = (there - here).norm(dim=1).median().item()
        self.change, self.pay, self.n = x[:, 56:73], x[:, 73], len(x)
        angle = lambda a: torch.cat([torch.atan2(x[:, a : a + 8], x[:, a + 8 : a + 16]), x[:, a + 16 : a + 25]], 1)  # noqa: E731
        self.at, self.reached = angle(0), angle(31)
        group = torch.arange(len(self.kept), device="cuda")[self.kept] // size
        _, group = group.unique(return_inverse=True)
        self.near, self.far = self._neighbours(here, there, group)

    def _neighbours(self, here, there, group):
        """From every step on: the nearest recorded state of each episode, and how far it is."""
        m, near, far = int(group.max()) + 1, [], []
        norm = here.square().sum(1)
        for part in there.split(1000):
            d = part.square().sum(1, keepdim=True) + norm - 2 * part @ here.T
            best = torch.full((len(part), m), torch.inf, device="cuda").scatter_reduce(1, group.expand(len(part), -1), d, "amin")
            which = torch.zeros((len(part), m), dtype=torch.long, device="cuda")
            hit = d == best.gather(1, group.expand(len(part), -1))
            which.scatter_reduce_(1, group.expand(len(part), -1), torch.where(hit, torch.arange(self.n, device="cuda"), 0), "amax")
            near.append(which)
            far.append(best.clamp(min=0).sqrt() / self.step)
        return torch.cat(near), torch.cat(far)

    def gains(self, coordinate, sign):
        """Per (step, neighbour): the coordinate's move by the step and the jump; pay for coordinate None."""
        if coordinate is None:
            return self.pay[:, None].expand(-1, self.near.shape[1])
        jump = self.at[:, coordinate][self.near] - self.reached[:, [coordinate]]
        if coordinate < 8:
            jump = (jump + np.pi) % (2 * np.pi) - np.pi
        return sign * (self.change[:, [coordinate]] + jump)

    def goes_on(self, gain, reach):
        """Best gain per step that can be kept up for ever with jumps up to ``reach``: what the best walk still gains in its second half."""
        gain, value = torch.where(self.far <= reach, gain, -torch.inf), torch.zeros(self.n, dtype=torch.double, device="cuda")
        for t in range(STEPS):
            if t == STEPS // 2:
                half = value
            value = (gain + value[self.near]).amax(1).clamp(min=-1e6)
        return (value.max() - half.max()).item() / (STEPS - STEPS // 2)

    def gap(self, coordinate, sign):
        gain, floor = self.gains(coordinate, sign), 2 * np.pi / STEPS / 2 if coordinate < 8 else 1e-3
        if self.goes_on(gain, WIDEST) < floor:
            return np.inf
        low, high = 0.0, WIDEST
        while high - low > 0.03 * high:
            middle = (low + high) / 2 if low else high / 2
            low, high = (low, middle) if self.goes_on(gain, middle) >= floor else (middle, high)
            if high < 0.02:
                break
        return high


def main():
    from event import MOVED, STILL, sets

    rows = torch.load(FORK, map_location="cpu", weights_only=False)["storage"].numpy()
    encoder, names = Selves(OUT + "75k_1_0.pt"), MOVED + STILL
    print(f"{'set':10}{'forwards':>10}{'backwards':>10}   turning per step with jumps up to 1, 2 (forwards)   pay per step up to 0.5, 1, 2")
    for name in names:
        data = Lived(rows, sets(rows)[name].ravel(), encoder)
        turn, pay = data.gains(1, 1), data.gains(None, 1)
        print(f"{name:10}{data.gap(1, 1):10.2f}{data.gap(1, -1):10.2f}   ", *(f"{data.goes_on(turn, r):8.4f}" for r in (1, 2)), "   ", *(f"{data.goes_on(pay, r):6.2f}" for r in (0.5, 1, 2)), flush=True)
        if name == "100k":
            others = [(k, s, data.goes_on(data.gains(k, s), WIDEST)) for k in range(COORDS) if k != 1 for s in (1, -1)]
            print("   any other coordinate that can go on with jumps up to", WIDEST, ":", [(k, s, round(v, 4)) for k, s, v in others if v > 1e-3], " one lived step is", round(data.step, 3))
        del data
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
