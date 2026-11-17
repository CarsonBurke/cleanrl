"""Program a Cartesian stance force through HalfCheetah's sagittal Jacobian.

The capsule endpoints follow the installed v4 XML. Geometric clearance gates a
horizontal push (or lift) and the actuator gears convert joint torque to control.
The frozen PPO actor handles balance, touchdown and swing.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_space import core


class ContactResidual(torch.nn.Module):
    def __init__(self, actor, ckpt, force, geometry):
        super().__init__()
        self.actor = actor
        means = torch.as_tensor(ckpt.obs_means, dtype=torch.float32, device=core.DEVICE)
        scale = torch.as_tensor(np.sqrt(ckpt.obs_variances + core.OBS_EPS), dtype=torch.float32,
                                device=core.DEVICE)
        self.register_buffer("means", means)
        self.register_buffer("scale", scale)
        self.register_buffer("force", means.new_tensor(force))
        for name, values in geometry.items():
            self.register_buffer(name, means.new_tensor(values))

    def kinematics(self, raw):
        pitch = raw[:, 1, None]
        angle = raw[:, 2:8].reshape(-1, 2, 3).cumsum(-1) + pitch[..., None]
        cos, sin = angle.cos(), angle.sin()
        x, z = self.shin.unbind(-1)
        sx = cos[..., :2] * x + sin[..., :2] * z
        sz = cos[..., :2] * z - sin[..., :2] * x
        x, z = self.feet.unbind(-1)
        ex = cos[..., 2:] * x + sin[..., 2:] * z
        ez = cos[..., 2:] * z - sin[..., 2:] * x
        lower = ez.argmin(-1, keepdim=True)
        fx, fz = ex.gather(-1, lower), ez.gather(-1, lower)
        lx = torch.cat((sx, fx), -1).flip(-1).cumsum(-1).flip(-1)
        lz = torch.cat((sz, fz), -1).flip(-1).cumsum(-1).flip(-1)
        # The qpos vertical slide is relative to the torso's XML position.
        clearance = raw[:, :1] + self.height - pitch.sin() * self.hips + lz[..., 0] - self.radii
        return clearance, lx, lz

    def correction(self, obs):
        rows = torch.arange(len(obs), device=obs.device) % len(self.means)
        raw = obs * self.scale[rows] + self.means[rows]
        clearance, lx, lz = self.kinematics(raw)
        stance = ((0.012 - clearance) / 0.016).sigmoid()
        horizontal, vertical = self.force.unbind(-1)
        # Actuators push the foot against the intended ground reaction.
        return ((-horizontal[:, None] * lz + vertical[:, None] * lx)
                * stance[..., None] / self.gear).flatten(1)

    def forward(self, obs):
        a, b = F.softplus(self.actor(obs)).chunk(2, -1)
        fraction = (a / (a + b).clamp_min(1e-12) + self.correction(obs) / 2).clamp(1e-6, 1 - 1e-6)
        excess = 8 * torch.cat(((a + b) * fraction, (a + b) * (1 - fraction)), -1)
        return excess + torch.log(-torch.expm1(-excess))


def model_geometry(model):
    """Read the installed model's local vectors and capsule endpoints once."""
    import mujoco

    hips, gear, shin, feet, radii = [], [], [], [], []
    for prefix in ("b", "f"):
        names = [prefix + suffix for suffix in ("thigh", "shin", "foot")]
        hips.append(model.body(names[0]).pos[0])
        gear.append([model.actuator(name).gear[0] for name in names])
        shin.append([model.body(name).pos[[0, 2]].copy() for name in names[1:]])
        foot = model.geom(names[-1])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, foot.quat)
        offset = foot.size[1] * rotation.reshape(3, 3)[:, 2]
        feet.append([(foot.pos - offset)[[0, 2]], (foot.pos + offset)[[0, 2]]])
        radii.append(foot.size[0])
    return {name: np.asarray(values) for name, values in
            dict(hips=hips, gear=gear, shin=shin, feet=feet, radii=radii,
                 height=model.body("torso").pos[2]).items()}


def verify_kinematics(actor):
    """Compare geometric clearance and force moment arms to MuJoCo directly."""
    import gymnasium
    import mujoco

    path = core.REPO / "benchmarks/weight_programming_sol61/baseline_1_mode.npz"
    with np.load(path) as trace:
        raw = trace["raw_obs"][0, ::41]
    env = gymnasium.make("HalfCheetah-v4")
    try:
        base = env.unwrapped
        expected = [[], [], []]
        for obs in raw:
            base.data.qpos[1:] = obs[:8]
            mujoco.mj_forward(base.model, base.data)
            clearance, lx, lz = [], [], []
            for prefix in ("b", "f"):
                geom = base.data.geom(prefix + "foot")
                radius, length = base.model.geom(prefix + "foot").size[:2]
                axis = geom.xmat.reshape(3, 3)[:, 2]
                foot = geom.xpos - np.copysign(length, axis[2]) * axis
                pivots = np.stack([base.data.joint(prefix + name).xanchor
                                   for name in ("thigh", "shin", "foot")])
                clearance.append(foot[2] - radius)
                lx.append((foot - pivots)[:, 0])
                lz.append((foot - pivots)[:, 2])
            for values, observation in zip(expected, (clearance, lx, lz)):
                values.append(observation)
    finally:
        env.close()
    got = actor.kinematics(torch.as_tensor(raw, device=core.DEVICE))
    errors = [float(np.abs(value.cpu().numpy() - np.asarray(want)).max())
              for value, want in zip(got, expected)]
    if max(errors) > 1e-5:
        raise RuntimeError(f"Capsule kinematics disagrees with MuJoCo: {errors}")
    return {"poses": len(raw), "max_abs_error_m": dict(zip(("clearance", "lx", "lz"), errors)),
            "trace_sha256": core.sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=610256)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    source = core.build_agent(ckpt.model)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__), "arms": {}}
    settings = {
        "source_c8": None, "rear_thrust": ((24, 0), (0, 0)),
        "front_thrust": ((0, 0), (24, 0)), "both_thrust": ((24, 0), (24, 0)),
        "rear_brake": ((-24, 0), (0, 0)), "both_lift": ((0, 30), (0, 30)),
        "rear_thrust_lift": ((24, 30), (0, 0)),
    }
    import gymnasium
    env = gymnasium.make("HalfCheetah-v4")
    try:
        geometry = model_geometry(env.unwrapped.model)
    finally:
        env.close()
    report["geometry"] = {name: values.tolist() for name, values in geometry.items()}
    report["geometry_parity"] = verify_kinematics(
        ContactResidual(source.actor, ckpt, settings["rear_thrust"], geometry)
    )
    normal_force = {}
    load = np.empty(6)

    def inspect_contacts(step, envs):
        if step < 100 or step % 3:
            return
        import mujoco
        for wrapped in envs.envs[:2]:
            base = wrapped.unwrapped
            for i in range(base.data.ncon):
                contact = base.data.contact[i]
                names = [base.model.geom(g).name for g in (contact.geom1, contact.geom2)]
                if "floor" in names:
                    mujoco.mj_contactForce(base.model, base.data, i, load)
                    name = names[1 - names.index("floor")]
                    normal_force[name] = normal_force.get(name, 0) + float(load[0])

    for spec, force in settings.items():
        actor = (ConcentrationReference(source.actor, 8) if force is None
                 else ContactResidual(source.actor, ckpt, force, geometry)).eval()
        example = torch.zeros((args.episodes, 17), device=core.DEVICE)
        replay = CapturedActor(actor, example)
        agent = SimpleNamespace(actor=replay, action_low=source.action_low, action_scale=source.action_scale)
        start = time.perf_counter()
        result = core.rollout(agent, ckpt, episodes=args.episodes, seed=args.seed, mode="mode",
                              on_step=inspect_contacts if force is None else None)
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=result["return"].tolist(),
                     fails=int((result["return"] < 5000).sum()))
        if force is None:
            report["source_contact_normal_force_share"] = {
                name: value / sum(normal_force.values()) for name, value in normal_force.items()
            }
        else:
            entry["paired_vs_source_c8"] = core.paired(result["return"], report["arms"]["source_c8"]["modes"]["mode"]["returns"])
        scalars = 13263 + sum(buffer.numel() for buffer in actor.buffers())
        report["arms"][spec] = {"manifest": {"actor_scalars": scalars}, "force": force,
                                "modes": {"mode": entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, spec, "mode", entry)
        print(spec, entry["return"], entry.get("paired_vs_source_c8"), flush=True)


if __name__ == "__main__":
    main()
