"""Peng et al. teacher-student assay on the paper's architecture and on ours, no RL involved.

Students learn a fixed unshifted teacher from identical initializations and batches and differ
only in the shift. Every arm runs paired seeds in one vmapped forward; Adam over stacked
parameters is element-wise, so seeds do not interact.

``paper`` builds Eq. 2 with Eq. 11 initialization. The paper does not state lr or batch size for
this model, so Adam(1e-3) and 256 Gaussian inputs per step are assumptions, and 10k steps follows
its "online_10k" figure names. SiTU keeps its design pre-activation variance of 2. ``ours``
builds the control's ResidualMLP with the control's lr, anneal, eps and matrix normalization.
Its teachers are a random control network on Gaussian inputs and the 8M control actor and critic
on saved rollout states (one stationary supervised problem each, no bootstrap, no PPO).

Decision rules fixed before the first run:
- The assay is valid only if ReLU at (50, 200, 20) reproduces the paper: Eq. 3 and Eq. 9 lose
  early and finish lower than unshifted in at least 7/8 seeds. Otherwise nothing below counts.
- A shift transfers to an arm if it finishes lower in at least 7/8 seeds, and harms it if higher
  in at least 7/8; anything else is unresolved.
- Harm on the ``ours`` trained teachers means the RL deficit does not need RL to explain it.
  No harm there points at the RL loop or at noise, and says nothing further about which.

    python scripts/audit_activation_centering_teacher_student.py paper OUTPUT_JSON
    python scripts/audit_activation_centering_teacher_student.py ours CONTROL_RUN_DIR OUTPUT_JSON
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, grad_and_value, vmap
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanrl import ppo_continuous_action_sepclip_centered_activation_v1 as centered
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
SEEDS = 8
BATCH = 256
RELU_BIAS = 1.0 / np.sqrt(6.0 * np.pi)  # Eq. 16
OBS_DIM = 17


def shift(activation, mode):
    """Apply a shift mode to post-activations whose last axis is neurons."""
    if mode == "none":
        return activation
    if mode == "eq3":
        return activation - RELU_BIAS
    mean = activation.mean(dim=-1, keepdim=True)
    return activation - (mean.detach() if mode == "eq9_detach" else mean)


class PaperBlock(nn.Module):
    """Eq. 2 block: x + W2 phi(W1 LN(x)), without biases."""

    def __init__(self, d, m, activation, mode):
        super().__init__()
        self.activation, self.mode = activation, mode
        self.up = nn.Linear(d, m, bias=False)
        self.down = nn.Linear(m, d, bias=False)
        nn.init.uniform_(self.up.weight, -1.0 / np.sqrt(d), 1.0 / np.sqrt(d))
        nn.init.uniform_(self.down.weight, -1.0 / np.sqrt(m), 1.0 / np.sqrt(m))
        if activation == "situ":
            self.gate = nn.Linear(d, m, bias=False)
            nn.init.uniform_(self.gate.weight, -1.0 / np.sqrt(d), 1.0 / np.sqrt(d))
            self.gate.weight.data.mul_(np.sqrt(6.0))
            self.up.weight.data.mul_(np.sqrt(6.0))

    def post_activation(self, x):
        u = F.layer_norm(x, x.shape[-1:])
        if self.activation == "relu":
            return F.relu(self.up(u))
        return situ_glu(self.gate(u), self.up(u))

    def forward(self, x):
        return x + self.down(shift(self.post_activation(x), self.mode))


class PaperModel(nn.Module):
    def __init__(self, d, m, depth, activation, mode):
        super().__init__()
        self.blocks = nn.ModuleList(PaperBlock(d, m, activation, mode) for _ in range(depth))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x

    def probe(self, x):
        """Post-activations of every block for the removed-energy decomposition."""
        activations = []
        for block in self.blocks:
            activations.append(block.post_activation(x))
            x = block(x)
        return activations


def make_ours(output_dim, output_std, modes):
    """Control ResidualMLP whose branches apply a per-stage shift."""
    model = control.ResidualMLP(OBS_DIM, output_dim, output_std=output_std)
    for stage, mode in zip((model.first, model.second), modes):
        branch = stage[0]

        def forward(x, branch=branch, mode=mode):
            return branch.down(shift(situ_glu(branch.gate(x), branch.up(x)), mode))

        branch.forward = forward
    return model


def ours_probe(model, x):
    first = model.first[0]
    activation = situ_glu(first.gate(x), first.up(x))
    h = F.normalize(model.first(x), p=2, dim=-1)
    second = model.second[0]
    return [activation, situ_glu(second.gate(8.0 * h), second.up(8.0 * h))]


def normalize_ours(params):
    """Control's normalize_matrices with a leading seed axis."""
    with torch.no_grad():
        for name, weight in params.items():
            axis = 1 if name.endswith("down.weight") else 2
            if name.endswith(("gate.weight", "up.weight", "down.weight", "head.0.weight")):
                weight.div_(torch.linalg.vector_norm(weight, dim=axis, keepdim=True))


def decomposition(activations):
    """Share of activation energy Eq. 9 removes: static bias against state-dependent signal."""
    rows = []
    for activation in activations:
        sample_mean = activation.mean(dim=-1)
        energy = activation.square().mean()
        static = sample_mean.mean().square()
        rows.append({"static_share": (static / energy).item(),
                     "state_dependent_share": (sample_mean.var() / energy).item(),
                     "sharpness_ratio": (torch.linalg.eigvalsh(activation.T @ activation)[-1]
                                         / torch.linalg.eigvalsh((activation - sample_mean[:, None]).T
                                                                 @ (activation - sample_mean[:, None]))[-1]).item()})
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def stacked(builder, seeds, base_seed):
    states = []
    for seed in range(seeds):
        torch.manual_seed(base_seed + seed)
        states.append(builder().to(DEVICE).state_dict())
    return {name: torch.stack([state[name] for state in states]).clone().requires_grad_()
            for name in states[0]}


def train(student_builder, target_fn, sample, eval_x, steps, lr, eps, anneal, normalize, student_params):
    """One arm: returns held-out MSE per seed at log-spaced steps."""
    model = student_builder().to(DEVICE)
    params = {name: value.detach().clone().requires_grad_() for name, value in student_params.items()}
    if normalize:
        normalize_ours(params)
    optimizer = torch.optim.Adam(list(params.values()), lr=lr, eps=eps, fused=True)

    def seed_loss(seed_params, x, y):
        return (functional_call(model, seed_params, (x,)) - y).square().mean()

    gradient = vmap(grad_and_value(seed_loss))
    with torch.no_grad():
        eval_y = target_fn(eval_x)
    evaluate = vmap(seed_loss)
    marks = np.unique(np.geomspace(1, steps, 40).astype(int)).tolist()
    curve = {}
    generator = torch.Generator(device=DEVICE).manual_seed(12345)
    for step in range(1, steps + 1):
        x = sample(generator)
        with torch.no_grad():
            y = target_fn(x)
        grads, _ = gradient({k: v.detach() for k, v in params.items()}, x, y)
        for name, value in params.items():
            value.grad = grads[name]
        if anneal:
            optimizer.param_groups[0]["lr"] = lr * (1.0 - (step - 1.0) / steps)
        optimizer.step()
        if normalize:
            normalize_ours(params)
        if step in marks:
            with torch.no_grad():
                curve[step] = evaluate({k: v.detach() for k, v in params.items()}, eval_x, eval_y).tolist()
    return curve, {k: v.detach() for k, v in params.items()}, model


def summarize(curves, baseline="none"):
    base = curves[baseline]["curve"]
    steps = sorted(base)
    early = steps[len(steps) // 2]
    final = steps[-1]
    rows = {}
    for mode, record in curves.items():
        curve = record["curve"]
        rows[mode] = {
            "final_median": float(np.median(curve[final])),
            "early_median": float(np.median(curve[early])),
            "final_lower_seeds": int(sum(a < b for a, b in zip(curve[final], base[final]))),
            "early_higher_seeds": int(sum(a > b for a, b in zip(curve[early], base[early]))),
            "final_log10_ratio_median": float(np.median(np.log10(np.array(curve[final]) / np.array(base[final])))),
            "early_step": early,
            "energy": record.get("energy"),
        }
    return rows


def run_paper(output):
    results = {}
    for d, m, depth in ((50, 200, 20), (20, 80, 10), (64, 43, 2)):
        for activation, modes in (("relu", ("none", "eq3", "eq9", "eq9_detach")),
                                  ("situ", ("none", "eq9", "eq9_detach"))):
            builder = lambda mode: (lambda: PaperModel(d, m, depth, activation, mode))
            teacher_params = stacked(builder("none"), SEEDS, 1000)
            teacher = builder("none")().to(DEVICE)
            target = lambda x: vmap(lambda p, xi: functional_call(teacher, p, (xi,)))(
                {k: v.detach() for k, v in teacher_params.items()}, x)
            student_params = stacked(builder("none"), SEEDS, 2000)
            sample = lambda g: torch.randn(SEEDS, BATCH, d, device=DEVICE, generator=g)
            eval_x = torch.randn(SEEDS, 4096, d, device=DEVICE,
                                 generator=torch.Generator(device=DEVICE).manual_seed(7))
            curves = {}
            for mode in modes:
                curve, params, model = train(builder(mode), target, sample, eval_x, 10000, 1e-3, 1e-8,
                                             False, False, student_params)
                with torch.no_grad():
                    seed0 = {k: v[0] for k, v in params.items()}
                    for name, value in seed0.items():
                        dict(model.named_parameters())[name].data.copy_(value)
                    energy = decomposition(model.probe(eval_x[0]))
                curves[mode] = {"curve": curve, "energy": energy}
            key = f"paper_d{d}_m{m}_L{depth}_{activation}"
            results[key] = {"summary": summarize(curves), "curves": {k: v["curve"] for k, v in curves.items()}}
            print(key, json.dumps(results[key]["summary"]), flush=True)
            Path(output).write_text(json.dumps(results))


def check_ours_matches_production():
    """The patched branches must be the shipped control and the shipped Eq. 9 variant."""
    x = torch.randn(64, OBS_DIM, device=DEVICE)
    torch.manual_seed(5)
    reference = control.ResidualMLP(OBS_DIM, 12, output_std=0.01).to(DEVICE)
    torch.manual_seed(5)
    plain = make_ours(12, 0.01, ("none", "none")).to(DEVICE)
    torch.manual_seed(5)
    shifted = centered.ResidualMLP(OBS_DIM, 12, output_std=0.01).to(DEVICE)
    both = make_ours(12, 0.01, ("eq9", "eq9")).to(DEVICE)
    both.load_state_dict(shifted.state_dict())
    assert torch.equal(reference(x), plain(x)) and torch.equal(shifted(x), both(x))


def run_ours(run_dir, output):
    check_ours_matches_production()
    snapshots = sorted(Path(run_dir).glob("diagnostic_snapshot_*.pt"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    payload = torch.load(snapshots[-1], map_location=DEVICE, weights_only=False)
    states = load_states(snapshots)
    state_dict = payload["model"]
    head_of = lambda prefix: {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    train_x, eval_states = states[:-4096], states[-4096:]
    problems = {
        "random_teacher_gaussian": (12, 0.01, None),
        "trained_actor_states": (12, 0.01, head_of("actor.")),
        "trained_critic_states": (1, 1.0, head_of("critic.")),
    }
    arms = {"none": ("none", "none"), "both_eq9": ("eq9", "eq9"), "first_eq9": ("eq9", "none"),
            "second_eq9": ("none", "eq9"), "both_eq9_detach": ("eq9_detach", "eq9_detach")}
    results = {}
    for name, (output_dim, output_std, teacher_state) in problems.items():
        teacher_builder = lambda: make_ours(output_dim, output_std, ("none", "none"))
        builder = lambda modes: (lambda: make_ours(output_dim, output_std, modes))
        teacher = teacher_builder().to(DEVICE)
        if teacher_state is None:
            teacher_params = stacked(teacher_builder, SEEDS, 1000)
            normalize_ours(teacher_params)
            target = lambda x: vmap(lambda p, xi: functional_call(teacher, p, (xi,)))(
                {k: v.detach() for k, v in teacher_params.items()}, x)
            sample = lambda g: torch.randn(SEEDS, BATCH, OBS_DIM, device=DEVICE, generator=g)
            eval_x = torch.randn(SEEDS, 4096, OBS_DIM, device=DEVICE,
                                 generator=torch.Generator(device=DEVICE).manual_seed(7))
        else:
            teacher.load_state_dict(teacher_state)
            target = lambda x: teacher(x)
            sample = lambda g: train_x[torch.randint(len(train_x), (SEEDS, BATCH), device=DEVICE, generator=g)]
            eval_x = eval_states.expand(SEEDS, -1, -1)
        student_params = stacked(teacher_builder, SEEDS, 2000)
        curves = {}
        for arm, modes in arms.items():
            curve, params, model = train(builder(modes), target, sample, eval_x, 5000, 0.0024, 1e-5,
                                         True, True, student_params)
            with torch.no_grad():
                for key, value in params.items():
                    dict(model.named_parameters())[key].data.copy_(value[0])
                energy = decomposition(ours_probe(model, eval_x[0]))
            curves[arm] = {"curve": curve, "energy": energy}
        results[name] = {"summary": summarize(curves), "curves": {k: v["curve"] for k, v in curves.items()}}
        print(name, json.dumps(results[name]["summary"]), flush=True)
        Path(output).write_text(json.dumps(results))


def load_states(snapshots):
    collected = []
    for path in snapshots:
        payload = torch.load(path, map_location=DEVICE, weights_only=False)
        collected.append(payload["batch"]["obs"])
    return torch.cat([states.reshape(-1, OBS_DIM) for states in collected]).float()


def main():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    if sys.argv[1] == "paper":
        run_paper(sys.argv[2])
    else:
        run_ours(sys.argv[2], sys.argv[3])


if __name__ == "__main__":
    main()
