"""GPU-resident HalfCheetah-v4 physics with a nine-variable primal Newton solve."""

from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import torch

from cleanrl.shared.hc_rtc_v1 import compile_kernel


def _rotation(quat):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    return rotation.reshape(3, 3)


def _parameters(m):
    # Reject other XMLs and changes to the specialized contact/integration model.
    if mujoco.__version__ != "2.3.3" or gymnasium.__version__ != "0.29.1":
        raise ValueError("Expected MuJoCo 2.3.3 and Gymnasium 0.29.1")
    xml = Path(gymnasium.__file__).parent / "envs/mujoco/assets/half_cheetah.xml"
    ref = mujoco.MjModel.from_xml_path(str(xml))
    for obj, expected, fields in (
        (
            m.opt,
            ref.opt,
            "gravity wind density viscosity timestep integrator solver cone iterations tolerance impratio disableflags enableflags",
        ),
        (
            m,
            ref,
            (
                "body_parentid body_quat body_pos body_ipos body_iquat body_mass body_inertia "
                "geom_bodyid geom_pos geom_quat geom_size geom_type geom_conaffinity geom_contype geom_solref geom_solimp "
                "geom_condim geom_friction geom_margin geom_gap jnt_type jnt_pos jnt_axis jnt_range jnt_limited "
                "jnt_solimp jnt_solref jnt_margin dof_damping dof_armature dof_frictionloss jnt_stiffness "
                "actuator_gainprm actuator_biasprm actuator_gear actuator_trnid actuator_ctrlrange qpos0 qpos_spring"
            ),
        ),
    ):
        for key in fields.split():
            if not np.array_equal(getattr(obj, key), getattr(expected, key)):
                raise ValueError(
                    f"Only unmodified HalfCheetah-v4 is supported, unexpected {key}"
                )

    inertia = [
        np.dot(_rotation(q)[1] ** 2, d)
        for q, d in zip(m.body_iquat[1:], m.body_inertia[1:])
    ]
    axis = np.stack([_rotation(q)[:, 2] for q in m.geom_quat[1:]])
    half = axis * m.geom_size[1:, 1:2]
    ends = np.stack((m.geom_pos[1:] + half, m.geom_pos[1:] - half), axis=1).reshape(
        16, 3
    )
    # Keep in sync with Model and Parameters. All fields use the same scalar type.
    return np.concatenate(
        (
            m.body_mass[1:],
            inertia,
            m.body_pos[1:, 0],
            m.body_pos[1:, 2],
            m.body_ipos[1:, 0],
            m.body_ipos[1:, 2],
            ends[:, 0],
            ends[:, 2],
            m.dof_armature,
            m.jnt_stiffness,
            m.dof_damping,
            m.actuator_gear[:, 0],
            m.jnt_range[:, 0],
            m.jnt_range[:, 1],
            m.dof_invweight0,
            m.body_invweight0[1:, 0],
            [m.opt.tolerance * m.stat.meaninertia * m.nv],
        )
    )


class _Engine:
    """A stream-ordered physics step. Caller owns state, clipped actions and output."""

    def __init__(self, model: mujoco.MjModel, dtype: torch.dtype = torch.float64):
        scalar = {torch.float32: "float", torch.float64: "double"}[dtype]
        self.params = torch.as_tensor(_parameters(model), device="cuda", dtype=dtype)
        header = Path(__file__).with_name("hc_dynamics_v1.h").read_text()
        kernel = Path(__file__).with_suffix(".cu").read_text()
        source = f"using Real = {scalar};\n#define DEVICE __device__ __forceinline__\n"
        source += header + "\n" + kernel
        source += f'\nstatic_assert(sizeof(Parameters)=={self.params.numel()}*sizeof(Real), "parameter layout");'
        self._launch = compile_kernel(self.prefix + source, self.kernel)


class HalfCheetah(_Engine):
    """Five physics ticks per clipped action. Use disjoint buffers or exact in-place state."""

    prefix = ""
    kernel = "hc_step"

    def step(
        self, state: torch.Tensor, action: torch.Tensor, out: torch.Tensor
    ) -> None:
        """Advance five ticks. State columns are qpos, qvel, qacc_warmstart. No autograd."""
        n = state.size(0)
        if state.shape != (n, 27) or out.shape != state.shape or action.shape != (n, 6):
            raise ValueError("Expected state/output (N,27) and clipped actions (N,6)")
        if any(
            t.dtype != self.params.dtype or t.requires_grad
            for t in (state, action, out)
        ):
            raise ValueError("Use detached tensors with the engine dtype")
        self._launch(n, self.params, state, action, out)


class HalfCheetahVector(_Engine):
    """Fused GPU vector env with same-step autoreset and float32 policy I/O.

    step returns observation, reward, truncation mask and final observation.
    There are no true terminations. Final observations are valid only for
    truncated lanes. All buffers are reused, copy them before the next call.
    Reset noise has Gym's distribution with independent GPU counter streams.
    """

    local_rows = 0
    prefix = "#define HC_VECTOR\n"
    kernel = "hc_vector"

    def __init__(
        self, model: mujoco.MjModel, num_envs: int, dtype=torch.float64, seed=1
    ):
        if not 0 < num_envs < 2**31:
            raise ValueError("Expected a positive int32 environment count")
        self._block_size = self.local_rows or 64
        if self.local_rows:
            self.prefix += f"#define HC_LDS {self.local_rows}\n"
        super().__init__(model, dtype)
        self.num_envs = num_envs
        self.state = torch.empty((num_envs, 27), device="cuda", dtype=dtype)
        self.ages = torch.empty(num_envs, device="cuda", dtype=torch.int32)
        self.rng = torch.empty(num_envs, device="cuda", dtype=torch.int64)
        self.obs = torch.empty((num_envs, 17), device="cuda", dtype=torch.float32)
        self.reward = torch.empty(num_envs, device="cuda", dtype=torch.float32)
        self.truncated = torch.empty(num_envs, device="cuda", dtype=torch.bool)
        self.terminal = torch.zeros_like(self.obs)
        self.reset(seed)

    def reset(self, seed=1):
        self.ages.fill_(-1)
        torch.arange(self.num_envs, out=self.rng)
        self.rng.bitwise_left_shift_(32).add_(seed * 104729)
        # Negative ages select reset before the kernel reads any action.
        self.step(torch.empty((self.num_envs, 6), device="cuda", dtype=torch.float32))
        return self.obs

    def step(self, action: torch.Tensor):
        """Actions can be unbounded. Gym charges control cost before clipping."""
        if (
            action.shape != (self.num_envs, 6)
            or action.dtype != torch.float32
            or action.requires_grad
        ):
            raise ValueError("Expected detached float32 actions with shape (N,6)")
        outputs = self.obs, self.reward, self.truncated, self.terminal
        self._launch(
            self.num_envs,
            self.params,
            self.state,
            action,
            self.ages,
            self.rng,
            *outputs,
            block_size=self._block_size,
        )
        return outputs
