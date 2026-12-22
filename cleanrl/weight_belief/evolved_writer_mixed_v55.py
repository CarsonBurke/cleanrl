"""V55 stores a mean and standard deviation for every weight.

Each decision samples acting weights from N(mean, sigma^2) and uses them once
in a deterministic policy. Writes are deterministic and change both moments, so
exploration noise cannot accumulate in the stored weights as it did in V43-V54.
The writer reads reward surprise times traces of the previous draws, which are
the sufficient statistics for the score of the mean and of sigma.

variance_scaled multiplies mean writes by sigma^2 relative to birth scale.
Hypothesis: consolidating evidence then slows drift without a visible clock.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import tyro

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.weight_belief.evolved_writer_hc_v50 import AdaptivePopulation
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Args as MixedArgs, main

WEIGHTS, ROWS = 176, 44
RHO_REF = -2.2521685
ACTING = [*range(25), *range(32, 38)]


@dataclass
class Args(MixedArgs):
    exp_name: str = Path(__file__).stem
    generations: int = 2000
    variance_scaled: bool = False
    """Scale each mean write by its variance."""
    learn_sigma: bool = True
    """Let writes change sigma. Off keeps the inherited sigma for life."""
    show_draws: bool = True
    """Off hides the sampled perturbations from the writer."""
    persistent: bool = False
    """Correlate draws within an episode at an inherited rate."""
    hc_only: bool = False


class GaussianPopulation(AdaptivePopulation):
    def __init__(self, n, *, variance_scaled=False, learn_sigma=True, show_draws=True,
                 persistent=False, native=False, seed=1):
        # Reuse the 44-row layout. Row 39 writes rho; rows 41-43 read sigma and credit.
        super().__init__(n, clocks=True, native=native, seed=seed)
        self.clocks = False
        # Unsampled: birth sigma per row, trace decay, baseline rate, persistence.
        self.genes = WEIGHTS + ROWS + 3
        self.persistent = persistent
        self.rho = self.w.new_zeros(n, ROWS, 4)
        self.initial_rho = torch.zeros_like(self.rho)
        self.rates = self.w.new_zeros(n, 3)
        self.draw = self.w.new_zeros(n, WEIGHTS)
        self.trace = self.w.new_zeros(n, 2, WEIGHTS)
        self.reward_state = self.w.new_zeros(n, 3)
        self.flags = self.w.new_tensor([learn_sigma, show_draws, variance_scaled])
        self.stats = self.w.new_zeros(n, 4)
        # Mean acting sigma at birth, entering each of five episodes, then at death.
        self.sigma_path = self.w.new_zeros(7, n)
        folder = Path(__file__).parents[1]/"shared"
        src = (folder/"writer_rng.h").read_text() + (folder/"writer_gaussian_v55.cu").read_text()
        self.launch = compile_kernel(src, "gaussian_step")

    def sigma(self):
        return torch.nn.functional.softplus(self.rho[:, ACTING]).mean((1, 2))

    def reset(self, genomes):
        extra = 3*genomes[:, WEIGHTS:]
        self.initial_rho.copy_((RHO_REF + extra[:, :ROWS])[..., None])
        self.rho.copy_(self.initial_rho)
        logits = extra[:, ROWS:] + extra.new_tensor([1.386, -3., 3.])
        self.rates.copy_(logits.sigmoid())
        if not self.persistent:
            self.rates[:, 2].zero_()
        self.reward_state.zero_()
        super().reset(genomes[:, :WEIGHTS])

    def boundary(self):
        super().boundary()
        # Terminal feedback has been consumed. Only the reward baseline carries.
        self.trace.zero_()
        self.draw.zero_()
        self.reward_state[:, 2].zero_()
        self.sigma_path[self.episode].copy_(self.sigma())

    def erase(self):
        """Forget everything acquired in life, including the reward baseline."""
        self.w.copy_(self.initial)
        self.rho.copy_(self.initial_rho)
        self.reward_state.zero_()

    def lifetime_metrics(self, lanes, calls):
        self.sigma_path[6].copy_(self.sigma())
        path = self.sigma_path[:, lanes].mean(1).tolist()
        cosine = torch.cosine_similarity(self.w[lanes].flatten(1), self.initial[lanes].flatten(1)).mean()
        out = {f"sigma/before_episode_{i}": path[i] for i in range(1, 6)}
        out |= {"sigma/end": path[6], "sigma/life_ratio": path[6]/max(path[0], 1e-12),
                "sigma/rms_used": (self.stats[lanes, 3].sum().item()/calls)**.5,
                "writes/cosine_with_birth": cosine.item()}
        names = ("trace_decay", "baseline_rate", "persistence")
        return out | {f"rates/{k}": v for k, v in zip(names, self.rates[lanes].mean(0).tolist())}

    @torch.no_grad()
    def step(self, x):
        if x.shape != (len(self.w), 18) or x.dtype != torch.float32:
            raise ValueError("Expected float32 policy inputs")
        self.launch(len(x)*256, x, self.w, self.rho, self.previous, self.radius, self.enabled,
                    self.delta, self.counter, self.position, self.rates, self.draw, self.trace,
                    self.reward_state, self.flags, self.stats, block_size=256)
        return {"action": self.previous}


def factory(args):
    return partial(GaussianPopulation, variance_scaled=args.variance_scaled, learn_sigma=args.learn_sigma,
                   show_draws=args.show_draws, persistent=args.persistent)


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args, population=factory(args), version=55, hc_only=args.hc_only)
