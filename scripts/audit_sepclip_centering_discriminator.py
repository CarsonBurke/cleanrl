"""Frozen-state discriminator for why Eq. 9 centering lost returns on the SepClip control.

Uses the saved weights, rollout batch and Adam state of control snapshots; no environment
steps. Each arm removes one direction from the SiTU product before the down projection:
``ones`` is Eq. 9, ``ones_first``/``ones_second`` isolate a stage and ``random_*`` removes a
random unit direction per branch, a same-rank null for "all-ones is special". Actor and
critic losses touch disjoint parameters, so every arm reads out both trunks separately.

Measures (1) function change at fixed weights, (2) gradient cosine to the control and
(3) one real update replay: 10 full-batch Adam steps from the saved moments, with each arm's
own start as its ratio and value reference. The control replay must reproduce the saved
post-update model.

Decision rules fixed before the first run:
- ``ones`` inside the random range on update efficiency: the loss has no all-ones-specific
  cause visible on control states.
- ``ones`` below the control and outside the random range: that trunk and stage are the
  candidate cause, worth one ablation.
- Function change alone is not a cause: control weights were trained without the shift.
- Limitation: these are control states. A variant-state deficit needs a variant capture.

    python scripts/audit_sepclip_centering_discriminator.py RUN_DIR OUTPUT_JSON
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Beta, kl_divergence
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanrl import ppo_continuous_action_sepclip_centered_activation_v1 as centered
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
NUM_RANDOM = 8
TRUNKS = ("actor", "critic")
STAGES = ("first", "second")


def branches(agent):
    for trunk in TRUNKS:
        for stage in STAGES:
            yield trunk, stage, getattr(getattr(agent, trunk), stage)[0]


def install(agent, directions):
    """Make each branch remove its unit direction, or restore the control's forward."""
    for trunk, stage, branch in branches(agent):
        direction = directions.get((trunk, stage))
        if direction is None:
            branch.__dict__.pop("forward", None)
            continue

        def forward(x, branch=branch, direction=direction):
            activation = situ_glu(branch.gate(x), branch.up(x))
            return branch.down(activation - (activation @ direction).unsqueeze(-1) * direction)

        branch.forward = forward


def make_arms(agent):
    hidden = agent.actor.first[0].hidden_dim
    ones = torch.full((hidden,), hidden ** -0.5, device=DEVICE)
    keys = [(trunk, stage) for trunk, stage, _ in branches(agent)]
    arms = {"control": {}, "ones": {key: ones for key in keys},
            "ones_first": {key: ones for key in keys if key[1] == "first"},
            "ones_second": {key: ones for key in keys if key[1] == "second"}}
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    for index in range(NUM_RANDOM):
        arms[f"random_{index}"] = {key: F.normalize(torch.randn(hidden, device=DEVICE, generator=generator), dim=0)
                                   for key in keys}
    return arms


def stage_geometry(branch, direction, x):
    activation = situ_glu(branch.gate(x), branch.up(x))
    raw = branch.down(activation)
    projected = branch.down(activation - (activation @ direction).unsqueeze(-1) * direction)
    return {"direction_cosine": F.cosine_similarity(raw, projected, dim=-1).mean().item(),
            "norm_median": raw.norm(dim=-1).median().item(),
            "projected_norm_median": projected.norm(dim=-1).median().item(),
            "projected_norm_p01": projected.norm(dim=-1).quantile(0.01).item()}


def policy_and_value(agent, obs):
    alpha, beta, value = agent.get_policy_and_value(obs)
    return alpha, beta, value.flatten()


def losses_and_gradients(agent, batch, args):
    alpha, beta, value = policy_and_value(agent, batch["obs"])
    logprob = agent.action_logprob(alpha, beta, batch["native"]).detach()
    agent.zero_grad(set_to_none=True)
    loss, _ = control.ppo_loss(agent, batch["obs"], batch["native"], logprob, batch["advantages"],
                               batch["returns"], value.detach(), args)
    loss.backward()
    gradients = {trunk: torch.cat([parameter.grad.flatten() for parameter in getattr(agent, trunk).parameters()])
                 for trunk in TRUNKS}
    agent.zero_grad(set_to_none=True)
    return gradients


def replay_update(agent, snapshot, batch, args):
    """One real update under the installed arm; returns its efficiency readouts."""
    with torch.no_grad():
        start_alpha, start_beta, start_value = policy_and_value(agent, batch["obs"])
        start_logprob = agent.action_logprob(start_alpha, start_beta, batch["native"])
    down_before = {(trunk, stage): branch.down.weight.detach().clone() for trunk, stage, branch in branches(agent)}
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    optimizer.load_state_dict(snapshot["optimizer"])
    actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
    for _ in range(args.update_epochs):
        loss, _ = control.ppo_loss(agent, batch["obs"], batch["native"], start_logprob, batch["advantages"],
                                   batch["returns"], start_value, args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
        torch.nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
        optimizer.step()
        agent.normalize_matrices()
    with torch.no_grad():
        alpha, beta, value = policy_and_value(agent, batch["obs"])
        logratio = agent.action_logprob(alpha, beta, batch["native"]) - start_logprob
        ratio = logratio.exp()
        kl = ((ratio - 1) - logratio).mean()
        gain = (batch["advantages"] * (ratio - 1)).mean()
        loss_before = 0.5 * (start_value - batch["returns"]).square().mean()
        loss_after = 0.5 * (value - batch["returns"]).square().mean()
        inert = {}
        for trunk, stage, branch in branches(agent):
            delta = branch.down.weight - down_before[trunk, stage]
            inert[f"{trunk}_{stage}_down_delta_dc"] = (
                delta.mean(dim=1).square().sum() * delta.shape[1] / delta.square().sum()).item()
    return {"surrogate_gain": gain.item(), "kl": kl.item(), "gain_per_sqrt_kl": (gain / kl.sqrt()).item(),
            "clipfrac": (((ratio < 0.8) | (ratio > 1.2)).float().mean()).item(),
            "value_loss_before": loss_before.item(), "value_loss_after": loss_after.item(),
            "value_loss_reduction": (1.0 - loss_after / loss_before).item(), **inert}


def audit_snapshot(path, updates_path, agent, arms):
    snapshot = torch.load(path, map_location=DEVICE, weights_only=False)
    args = SimpleNamespace(**{key: snapshot["args"][key] for key in (
        "update_epochs", "clip_coef", "clip_coef_upper", "norm_adv", "clip_vloss", "ent_coef", "vf_coef",
        "max_grad_norm")}, learning_rate=snapshot["optimizer"]["param_groups"][0]["lr"])
    if args.norm_adv or args.clip_vloss or args.clip_coef_upper != 0.2:
        raise ValueError("snapshot does not use the matched control settings")
    batch = {key: snapshot["batch"][key].to(DEVICE) for key in ("obs", "native", "advantages", "returns")}
    batch["obs"] = batch["obs"].float()
    report = {"global_step": snapshot["global_step"], "learning_rate": args.learning_rate, "arms": {}}

    # Eq. 9 through the arm mechanism must equal the shipped variant's branch.
    agent.load_state_dict(snapshot["model"])
    install(agent, arms["ones"])
    variant = centered.Agent(fake_envs()).to(DEVICE)
    variant.load_state_dict(snapshot["model"])
    with torch.no_grad():
        difference = (agent.actor(batch["obs"]) - variant.actor(batch["obs"])).abs().max().item()
    if difference > 1e-4:
        raise AssertionError(f"ones arm differs from the variant by {difference}")
    report["ones_arm_vs_variant_max_abs"] = difference

    install(agent, {})
    with torch.no_grad():
        base_alpha, base_beta, base_value = policy_and_value(agent, batch["obs"])
        h_actor = F.normalize(agent.actor.first(batch["obs"]), dim=-1)
        h_critic = F.normalize(agent.critic.first(batch["obs"]), dim=-1)
    base_gradients = losses_and_gradients(agent, batch, args)
    returns_std = batch["returns"].std().item()

    for name, directions in arms.items():
        agent.load_state_dict(snapshot["model"])
        install(agent, directions)
        arm = {}
        with torch.no_grad():
            alpha, beta, value = policy_and_value(agent, batch["obs"])
            arm["policy_kl_from_control"] = kl_divergence(Beta(base_alpha, base_beta), Beta(alpha, beta)).sum(-1).mean().item()
            arm["value_shift_over_returns_std"] = (value - base_value).square().mean().sqrt().item() / returns_std
            for (trunk, stage), direction in directions.items():
                inputs = batch["obs"] if stage == "first" else 8.0 * (h_actor if trunk == "actor" else h_critic)
                arm[f"{trunk}_{stage}_geometry"] = stage_geometry(getattr(getattr(agent, trunk), stage)[0], direction, inputs)
        gradients = losses_and_gradients(agent, batch, args)
        for trunk in TRUNKS:
            arm[f"{trunk}_gradient_cosine"] = F.cosine_similarity(gradients[trunk], base_gradients[trunk], dim=0).item()
            arm[f"{trunk}_gradient_norm"] = gradients[trunk].norm().item()
        arm.update(replay_update(agent, snapshot, batch, args))
        if name == "control" and updates_path.exists():
            saved = torch.load(updates_path, map_location=DEVICE, weights_only=False)["model_after_update"]
            state = agent.state_dict()
            arm["replay_max_abs_vs_saved"] = max((state[key] - saved[key]).abs().max().item() for key in state)
            arm["replay_max_saved_step"] = max((saved[key] - snapshot["model"][key]).abs().max().item() for key in state)
        report["arms"][name] = arm
    return report


def fake_envs():
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32))


def main():
    run, output = Path(sys.argv[1]), Path(sys.argv[2])
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    agent = control.Agent(fake_envs()).to(DEVICE)
    arms = make_arms(agent)
    results = {"run": str(run), "num_random": NUM_RANDOM, "snapshots": []}
    snapshots = sorted(run.glob("diagnostic_snapshot_*.pt"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    if not snapshots:
        raise FileNotFoundError(f"no diagnostic snapshots in {run}")
    for path in snapshots:
        updates = path.with_name(path.name.replace("diagnostic_snapshot", "diagnostic_updates"))
        results["snapshots"].append(audit_snapshot(path, updates, agent, arms))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
