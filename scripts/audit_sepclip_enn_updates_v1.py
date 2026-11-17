"""CUDA replay and counterfactual analysis of saved ENN PPO updates; use mlq.

These are fixed-batch optimizer/sensitivity experiments, not training runs or
estimates of counterfactual benchmark returns.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call, jvp
from torch.distributions import Beta, kl_divergence

from cleanrl import ppo_continuous_action_sepclip_enn_author_init_v3 as module
from cleanrl.shared.ppo_loop import device_minibatches
from cleanrl.shared.runtime import configure_runtime


def scalarize(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError("nonfinite audit result")
        return float(value.detach())
    if isinstance(value, dict):
        return {k: scalarize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scalarize(v) for v in value]
    return value


def rms(x):
    return x.square().mean().sqrt()


def axis(name):
    # V3 leaves input-projection rows free.
    if name.endswith("down.weight"):
        return 0
    if name == "head.0.weight":
        return 1
    return None


def block(name):
    if name.startswith("first.0.") or name.startswith("second.0."):
        stage, _, kind, *_ = name.split(".")
        return stage + "_" + ("coefficients" if kind == "activation" else kind)
    return "head"


def retract(parameters):
    return {name: value / value.norm(dim=axis(name), keepdim=True)
            if axis(name) is not None else value for name, value in parameters.items()}


def tensor_errors(left, right):
    rows = []
    def visit(a, b, path):
        if isinstance(a, torch.Tensor):
            if a.shape != b.shape:
                raise ValueError("shape mismatch: " + path)
            delta = a.double() - b.double()
            rows.append((path, delta.abs().max(), delta.square().sum(), b.double().square().sum()))
        elif isinstance(a, dict):
            if set(a) != set(b):
                raise ValueError("key mismatch: " + path)
            for key in a:
                visit(a[key], b[key], path + "." + str(key))
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                raise ValueError("length mismatch: " + path)
            for i, (x, y) in enumerate(zip(a, b)):
                visit(x, y, path + "." + str(i))
        elif a != b:
            raise ValueError(f"metadata mismatch: {path}: {a} != {b}")
    visit(left, right, "root")
    errors = torch.stack([row[1] for row in rows])
    squared = torch.stack([row[2] for row in rows]).sum()
    reference = torch.stack([row[3] for row in rows]).sum()
    return dict(max_absolute=float(errors.max()), relative_l2=float((squared / reference.clamp_min(1e-30)).sqrt()),
                worst_tensor=rows[int(errors.argmax())][0], tensors=len(rows))


class Audit:
    def __init__(self, snapshot):
        self.args = module.Args(**snapshot["args"])
        envs = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
                               single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32))
        self.agent = module.Agent(envs).cuda()
        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=self.args.learning_rate, eps=1e-5, fused=True)
        self.actor_parameters = tuple(self.agent.actor.parameters())
        self.critic_parameters = tuple(self.agent.critic.parameters())
        self.generator = torch.Generator(device="cuda")

        def loss(obs, native, old_logprob, advantages, returns, old_values):
            return module.ppo_loss(self.agent, obs, native, old_logprob, advantages, returns, old_values, self.args)
        self.loss = torch.compile(loss, fullgraph=True, mode=self.args.compile_mode, dynamic=False)
        self.normalize = torch.compile(self.agent.normalize_matrices, fullgraph=True,
                                       options={"triton.cudagraphs": False})

        def statistics(obs):
            return self.agent.actor(obs), self.agent.critic(obs).flatten()
        self.statistics = torch.compile(statistics, fullgraph=True, options={"triton.cudagraphs": False})

        def probe(obs):
            first, second = self.agent.actor.first[0], self.agent.actor.second[0]
            z1 = first.projection(obs)
            a1 = first.activation(z1)
            h = 8 * F.normalize(first.down(a1), dim=-1)
            z2 = second.projection(h)
            a2 = second.activation(z2)
            return h, z1, z2, a1, a2
        self.probe = torch.compile(probe, fullgraph=True, options={"triton.cudagraphs": False})

        def direction(parameters, tangent, obs):
            def call(p):
                return functional_call(self.agent.actor, retract(p), (obs,))
            return jvp(call, (parameters,), (tangent,))
        self.direction = torch.compile(direction, fullgraph=True, options={"triton.cudagraphs": False})

    def restore(self, snapshot, lr_scale=1.0):
        self.agent.load_state_dict(snapshot["pre_update"]["model"])
        self.optimizer.load_state_dict(copy.deepcopy(snapshot["pre_update"]["optimizer"]))
        for group in self.optimizer.param_groups:
            group["lr"] *= lr_scale
        self.generator.set_state(snapshot["pre_update"]["shuffle_rng"].cpu())

    @torch.no_grad()
    def evaluate(self, batch, old_policy, previous_policy=None):
        logits, values = self.statistics(batch["obs"])
        alpha, beta = (F.softplus(logits) + 1).chunk(2, -1)
        distribution = Beta(alpha, beta, validate_args=False)
        logprob = (distribution.log_prob(batch["native"]) - self.agent.log_action_scale).sum(-1)
        logratio = logprob - batch["logprob"]
        ratio = logratio.exp()
        advantages = batch["advantages"]
        pg = torch.maximum(-advantages * ratio,
                           -advantages * ratio.clamp(1 - self.args.clip_coef, 1 + self.args.clip_coef_upper)).mean()
        exact = kl_divergence(Beta(*old_policy), Beta(alpha.double(), beta.double())).sum(-1)
        active_clip = ((advantages > 0) & (ratio > 1 + self.args.clip_coef_upper)) | ((advantages < 0) & (ratio < 1 - self.args.clip_coef))
        weights = torch.softmax(logratio.double(), dim=0)
        metrics = dict(pg_loss=pg, pg_gain=-advantages.mean() - pg,
                       unclipped_pg_gain=(advantages * (ratio - 1)).mean(),
                       exact_kl=exact.mean(), exact_kl_p95=torch.quantile(exact, .95),
                       sample_approx_kl=((ratio - 1) - logratio).mean(),
                       ratio_outside_fraction=((ratio < 1 - self.args.clip_coef) | (ratio > 1 + self.args.clip_coef_upper)).float().mean(),
                       active_clipping_fraction=active_clip.float().mean(),
                       importance_ess_fraction=1 / (len(ratio) * weights.square().sum()),
                       value_loss=.5 * (values - batch["returns"]).square().mean())
        if previous_policy is not None:
            metrics["step_exact_kl"] = kl_divergence(Beta(*previous_policy), Beta(alpha.double(), beta.double())).sum(-1).mean()
        return metrics, (alpha.detach().double(), beta.detach().double()), logits.detach()

    @torch.no_grad()
    def old_policy(self, batch):
        logits, values = self.statistics(batch["obs"])
        alpha, beta = (F.softplus(logits) + 1).chunk(2, -1)
        logprob = (Beta(alpha, beta, validate_args=False).log_prob(batch["native"]) - self.agent.log_action_scale).sum(-1)
        check = dict(max_logprob_error=float((logprob - batch["logprob"]).abs().max()),
                     max_value_error=float((values - batch["values"]).abs().max()))
        if check["max_logprob_error"] > 2e-4 or check["max_value_error"] > 2e-4:
            raise AssertionError(f"saved old-policy mismatch: {check}")
        return (alpha.double(), beta.double()), check

    @torch.no_grad()
    def phase_changes(self, before, before_parameters, observations):
        after = self.probe(observations)
        result = {}
        for index, name in ((1, "first"), (2, "second")):
            branch = getattr(self.agent.actor, name)[0]
            old_z, new_z = before[index], after[index]
            coefficients = branch.activation.coefficients
            old_coeff = before_parameters[f"{name}.0.activation.coefficients"]
            old_basis, new_basis = branch.activation.basis(old_z), branch.activation.basis(new_z)
            by_coeff = ((coefficients - old_coeff) * old_basis).sum(-1)
            phase_terms = coefficients * (new_basis - old_basis)
            by_phase = phase_terms.sum(-1)
            actual = after[index + 2] - before[index + 2]
            torch.testing.assert_close(actual, by_coeff + by_phase, atol=1e-5, rtol=3e-4)
            omega = branch.activation.frequencies
            slope = -(old_coeff * omega * torch.sin((old_z[..., None] + (1 - 1 / 512)) * omega)).sum(-1)
            linear = by_coeff + slope * (new_z - old_z)
            row = dict(highest_mode_phase_change_rms=omega[-1] * rms(new_z - old_z),
                       activation_change_rms=rms(actual), coefficient_change_rms=rms(by_coeff),
                       phase_change_rms=rms(by_phase), high_modes_phase_change_rms=rms(phase_terms[..., 1:].sum(-1)),
                       dct_linearization_relative_error=(actual - linear).norm() / actual.norm().clamp_min(1e-30))
            if name == "second":
                old_w = before_parameters["second.0.projection.weight"]
                old_b = before_parameters["second.0.projection.bias"]
                direct = F.linear(before[0], branch.projection.weight - old_w, branch.projection.bias - old_b)
                upstream = F.linear(after[0] - before[0], branch.projection.weight)
                torch.testing.assert_close(new_z - old_z, direct + upstream, atol=1e-5, rtol=3e-4)
                row.update(direct_projection_z_change_rms=rms(direct), upstream_z_change_rms=rms(upstream))
            result[name] = row
        return result

    def replay(self, snapshot, lr_scale=1.0, freeze=None):
        self.restore(snapshot, lr_scale)
        batch = snapshot["batch"]
        old, check = self.old_policy(batch)
        initial, previous, _ = self.evaluate(batch, old)
        rows = []
        probe_obs = batch["obs"][::64]
        for epoch in range(self.args.update_epochs):
            for indices in device_minibatches(self.args.batch_size, self.args.minibatch_size, "cuda", self.generator):
                with torch.no_grad():
                    before = {name: p.detach().clone() for name, p in self.agent.actor.named_parameters()}
                    probe = tuple(value.detach().clone() for value in self.probe(probe_obs))
                torch.compiler.cudagraph_mark_step_begin()
                loss, _ = self.loss(batch["obs"][indices], batch["native"][indices], batch["logprob"][indices],
                                    batch["advantages"][indices], batch["returns"][indices], batch["values"][indices])
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients = {name: p.grad.detach().clone() for name, p in self.agent.actor.named_parameters()}
                if freeze is not None:
                    for name, p in self.agent.actor.named_parameters():
                        if freeze in name:
                            p.grad = None
                actor_norm = nn.utils.clip_grad_norm_(self.actor_parameters, self.args.max_grad_norm, foreach=True)
                critic_norm = nn.utils.clip_grad_norm_(self.critic_parameters, self.args.max_grad_norm, foreach=True)
                self.optimizer.step()
                with torch.no_grad():
                    ambient = {name: p - before[name] for name, p in self.agent.actor.named_parameters()}
                self.normalize()
                with torch.no_grad():
                    deltas = {name: p - before[name] for name, p in self.agent.actor.named_parameters()}
                    g2 = sum(g.square().sum() for g in gradients.values())
                    d2 = sum(d.square().sum() for d in deltas.values())
                    pairing = sum((gradients[name] * value).sum() for name, value in deltas.items())
                    ambient_pairing = sum((gradients[name] * value).sum() for name, value in ambient.items())
                    metrics, previous, _ = self.evaluate(batch, old, previous)
                    metrics.update(epoch=epoch + 1, actor_gradient_norm=actor_norm, critic_gradient_norm=critic_norm,
                                   gradient_dot_retracted_delta=pairing, gradient_dot_ambient_delta=ambient_pairing,
                                   descent_cosine=-pairing / (g2 * d2).sqrt().clamp_min(1e-30),
                                   actor_update_l2=d2.sqrt(), phase=self.phase_changes(probe, before, probe_obs))
                    rows.append(metrics)
        result = dict(lr_scale=lr_scale, freeze_actor_parameter_substring=freeze,
                      annealed_lr=self.optimizer.param_groups[0]["lr"], initial=initial, steps=rows, old_policy_check=check)
        if lr_scale == 1 and freeze is None:
            result["model_endpoint_error"] = tensor_errors(self.agent.state_dict(), snapshot["model"])
            result["optimizer_endpoint_error"] = tensor_errors(self.optimizer.state_dict(), snapshot["optimizer"])
            error2 = sum((p - snapshot["model"]["actor." + name]).square().sum()
                         for name, p in self.agent.actor.named_parameters())
            motion2 = sum((snapshot["model"]["actor." + name] - snapshot["pre_update"]["model"]["actor." + name]).square().sum()
                          for name, _ in self.agent.actor.named_parameters())
            result["model_endpoint_error"]["actor_error_relative_to_recorded_motion"] = float((error2 / motion2.clamp_min(1e-30)).sqrt())
            if result["model_endpoint_error"]["max_absolute"] > 2e-4:
                raise AssertionError(f"model replay mismatch: {result['model_endpoint_error']}")
            if result["model_endpoint_error"]["actor_error_relative_to_recorded_motion"] > 1e-3:
                raise AssertionError(f"actor motion replay mismatch: {result['model_endpoint_error']}")
        return scalarize(result)

    @torch.no_grad()
    def endpoint_probes(self, snapshot):
        self.restore(snapshot)
        batch = snapshot["batch"]
        old, _ = self.old_policy(batch)
        named = dict(self.agent.actor.named_parameters())
        initial = {name: snapshot["pre_update"]["model"]["actor." + name] for name in named}
        delta = {name: snapshot["model"]["actor." + name] - initial[name] for name in named}
        groups = sorted(set(block(name) for name in named))
        result = dict(scales=[], blocks=[], linear={})
        for scale in (0., .05, .1, .25, .5, 1.):
            parameters = retract({name: initial[name] + scale * delta[name] for name in named})
            for name, p in named.items():
                p.copy_(parameters[name])
            metrics, _, _ = self.evaluate(batch, old)
            result["scales"].append(dict(scale=scale, **metrics))
        for selected in groups + ["all_coefficients", "all_projections"]:
            belongs = {name for name in named if block(name) == selected
                       or selected == "all_coefficients" and "coefficients" in name
                       or selected == "all_projections" and ".projection." in name}
            for kind in ("only", "without"):
                parameters = retract({name: initial[name] + delta[name] * ((name in belongs) == (kind == "only")) for name in named})
                for name, p in named.items():
                    p.copy_(parameters[name])
                metrics, _, _ = self.evaluate(batch, old)
                result["blocks"].append(dict(block=selected, kind=kind, **metrics))
        subset = batch["obs"][::16]
        logits, linear_delta = self.direction(initial, delta, subset)
        alpha, beta = (F.softplus(logits) + 1).double().chunk(2, -1)
        sa, sb = logits.double().sigmoid().chunk(2, -1)
        da, db = (linear_delta.double() * torch.cat((sa, sb), -1)).chunk(2, -1)
        common = torch.polygamma(1, alpha + beta)
        quadratic = .5 * (((torch.polygamma(1, alpha) - common) * da.square()
                          + (torch.polygamma(1, beta) - common) * db.square()
                          - 2 * common * da * db).sum(-1)).mean()
        for name, p in named.items():
            p.copy_(snapshot["model"]["actor." + name])
        actual_logits, _ = self.statistics(subset)
        result["linear"] = dict(fisher_quadratic_prediction=quadratic,
                                actual_logit_delta_rms=rms(actual_logits - logits),
                                linear_logit_delta_rms=rms(linear_delta),
                                relative_logit_linearization_error=(actual_logits - logits - linear_delta).norm()
                                / (actual_logits - logits).norm().clamp_min(1e-30))
        return scalarize(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(1)
    first = torch.load(cli.snapshot[0], map_location="cuda", weights_only=False)
    audit = Audit(first)
    report = dict(scope="Fixed saved-batch replay and counterfactuals; no counterfactual return claim.",
                  counterfactual_qualifications=[
                      "LR scaling applies globally; actor/critic are independent with separately clipped gradients and fixed advantages.",
                      "Freezing parameters before clipping reallocates the available actor clip budget; these are constrained-update replays.",
                      "Endpoint interpolation is a direction/scale probe, not a scaled-LR optimizer trajectory.",
                      "Block-alone and leave-one-out effects are nonadditive because policy changes interact."],
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), snapshots=[])
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    for path in cli.snapshot:
        snapshot = torch.load(path, map_location="cuda", weights_only=False)
        if snapshot["args"] != first["args"] or snapshot["source"] != first["source"]:
            raise ValueError("mixed trainer/configuration snapshots")
        row = dict(snapshot=str(path), step=snapshot["global_step"], iteration=snapshot["iteration"],
                   saved_optimizer_updates=snapshot["optimizer_updates"], cases={})
        report["snapshots"].append(row)
        for name, scale, freeze in (("actual", 1., None), ("lr_quarter", .25, None), ("lr_tenth", .1, None),
                                    ("freeze_actor_coefficients", 1., "coefficients"),
                                    ("freeze_actor_projections", 1., ".projection.")):
            print(f"{snapshot['global_step']} replay {name}", flush=True)
            row["cases"][name] = audit.replay(snapshot, scale, freeze)
            cli.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{snapshot['global_step']} actual endpoint direction probes", flush=True)
        row["endpoint_probes"] = audit.endpoint_probes(snapshot)
        cli.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(output=str(cli.out), checkpoints=len(report["snapshots"]))), flush=True)


if __name__ == "__main__":
    main()
