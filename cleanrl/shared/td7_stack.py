"""K TD7 learners (SALE + LAP + state-dependent noise + wants) trained as one stacked batch.

Why
---
One learner's update is some 350 kernels of about 2 us each, far too small to fill the GPU, and N processes only take turns on it: eight together
do no more updates per second than one. Here every parameter carries a leading arm dimension, so K arms share the launches and fill the kernels.

What is per arm, as data: weights, moments, replay, priorities, value bounds, random numbers, wants of the batches (any allocation, any share),
how a target is read from the twins, how often targets and encoders are copied, how many updates it takes, whether it takes any.

Contracts
---------
- The rules are those of td7_practice_control_v2 / td7_practice_value_v11; ``tests/test_td7_stack.py`` pins one against the other.
- An arm's numbers come from its own generators, drawn only for chunks in which it learns: what runs beside it cannot change them.
- Updates come in pairs (critic; critic and actor), captured as one graph. An arm sits out a slot whose parity is not its next update's.
- Adam's bias corrections are host data (``schedule``), exact in float64 without float64 arithmetic on the GPU.
- Replay does not wrap: ``capacity`` must hold everything an arm will ever live.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cleanrl.shared.runtime import configure_compile_cache

LOG_STD_MIN, LOG_STD_MAX = -5, 0
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
FAN = 32  # entries per node of the priority tree
CHUNK = 100  # update slots whose random numbers are drawn at once; even
NETS = ("actor", "actor_target", "critic", "critic_target", "encoder", "fixed_encoder", "fixed_encoder_target")
OPTIMIZED = ("actor", "critic", "encoder")
METRICS = ("encoder_loss", "critic_loss", "q_values", "actor_loss", "sigma_mean", "sigma_min", "sigma_max", "pay_became", "pay_gain")


@dataclass
class LearnerArm:
    seed: int = 1
    play: bool = False
    """draw wants from the allocation; False makes every want of the batches the real pay"""
    practise: float = 0.5
    """share of the batches' wants that are not pure pay"""
    bare: float = 0.5
    """of those, the share that is a want of the table as it stands; the others lie anywhere between it and pay"""
    become: bool = True
    """a backup may continue as the other drawn self when that is worth more to this one"""
    mean_target: bool = False
    """targets read the mean of the twins (value_v11) instead of the lower one (control_v2)"""
    target_update_rate: int = 250
    encoder_update_rate: int = 250
    critic_repeat: int = 1
    """updates of the critic to one of the encoder; the actor takes every second of the encoder's"""


# ---- layouts: every network of all arms is one flat buffer, parameter after parameter, each a contiguous (members, in, out) block ---------
def layouts(state, action, want, zs, hidden):
    def lay(*layers):
        table, at = {}, 0
        for name, fan_in, fan_out in layers:
            for part, shape in (("weight", (fan_in, fan_out)), ("bias", (1, fan_out)))[: 1 if name == "q1_both" else 2]:
                table[f"{name}.{part}"] = (at, shape)
                at += shape[0] * shape[1]
        return table, at

    return dict(
        encoder=lay(("zs1", state, hidden), ("zs2", hidden, hidden), ("zs3", hidden, zs),
                    ("zsa1", zs + action, hidden), ("zsa2", hidden, hidden), ("zsa3", hidden, zs)),
        actor=lay(("l0", state + want, hidden), ("l1", zs + hidden + want, hidden), ("l2", hidden, hidden), ("head", hidden, 2 * action)),
        # q1 reads the twin's own features (q1.weight) and what both twins read alike (q1_both).
        critic=lay(("q0_both", state + action + want, hidden), ("q1", hidden, hidden), ("q1_both", 2 * zs + want, hidden), ("q2", hidden, hidden), ("q3", hidden, want)),
    )


def views(flat, table, members):
    """Weights the twins multiply with one and the same input are one (arms, in, 2 * out) block: one product per arm, the first twin's outputs first."""
    both = lambda name: 2 if name.endswith("_both.weight") else 1
    return [flat[members * at : members * (at + a * b)].view(members // both(name), a, both(name) * b) for name, (at, (a, b)) in table.items()]


def owners(table, members, arms):
    """The arm every number of a flat buffer belongs to."""
    return torch.cat([torch.arange(arms, dtype=torch.uint8).repeat_interleave(members // arms * a * b) for _, (a, b) in table.values()])


def kind(net):
    return net.replace("fixed_", "").replace("_target", "")


# ---- networks, on (members, batch, features) ---------------------------------------------------------------------------------------------
def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def product(x, w):
    """bmm in the pieces cuBLAS is quickest at. Its best kernel for our sizes works on tiles of 64 x 64 outputs and is taken only while there are no more
    tiles than SMs; just above that it takes one three times slower, which pays again once there are three tiles or so to an SM. Sixteen products of
    256 x 256 matrices take 14.6 us at once and 10.7 us in two halves (benchmarks/td7_fast/gemms.py). What is computed is the same."""
    members, rows, inner, out = *x.shape, w.shape[2]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    tiles = members * -(-rows // 64) * -(-out // 64)
    if inner > 300 or out < 256 or not sms < tiles < 3 * sms:
        return torch.bmm(x, w)
    pieces = -(-tiles // sms)
    if rows >= 256 * pieces:
        return torch.cat([torch.bmm(part, w) for part in x.split(-(-rows // pieces), 1)], 1)
    size = -(-members // pieces)
    return torch.cat([torch.bmm(a, b) for a, b in zip(x.split(size), w.split(size))])


def dense(x, w, b):
    return product(x, w) + b  # baddbmm would first copy the bias over its output; this addition fuses with what follows


def zs_net(p, state):
    x = F.elu(dense(state, p[0], p[1]))
    x = F.elu(dense(x, p[2], p[3]))
    return avg_l1_norm(dense(x, p[4], p[5]))


def zsa_net(p, zs, action):
    x = F.elu(dense(torch.cat([zs, action], 2), p[6], p[7]))
    x = F.elu(dense(x, p[8], p[9]))
    return dense(x, p[10], p[11])


def actor_net(p, state, zs, want):
    a = avg_l1_norm(dense(torch.cat([state, want], 2), p[0], p[1]))
    a = F.relu(dense(torch.cat([a, zs, want], 2), p[2], p[3]))
    a = F.relu(dense(a, p[4], p[5]))
    mu, log_std = torch.tanh(dense(a, p[6], p[7])).chunk(2, 2)
    return mu, LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)


def critic_keys(p, state, action, zsa, zs, want):
    """(members, batch, hidden): what the last layer reads. The twins are members 2k and 2k + 1."""
    arms, batch = state.shape[0], state.shape[1]
    apart = lambda x: x.view(arms, batch, 2, -1).transpose(1, 2).reshape(2 * arms, batch, -1)  # (arms, batch, 2 * out) -> (members, batch, out)
    h = avg_l1_norm(apart(product(torch.cat([state, action, want], 2), p[0])) + p[1])
    h = F.elu(product(h, p[2]) + apart(product(torch.cat([zsa, zs, want], 2), p[4])) + p[3])
    return F.elu(dense(h, p[5], p[6]))


def critic_net(p, state, action, zsa, zs, want):
    """(arms, 2, batch, want)"""
    return dense(critic_keys(p, state, action, zsa, zs, want), p[7], p[8]).view(state.shape[0], 2, state.shape[1], -1)


def judge(psi, want):
    """(arms, 2, batch, k) successor features judged by (arms, batch, k) wants -> (arms, 2, batch)."""
    return (psi * want[:, None]).sum(-1)


def lap_huber(td, least):
    """(arms, critics, batch) -> (arms,)"""
    return torch.where(td < least, 0.5 * td.square(), least * td).sum(1).mean(1)


def adam(flat, m, v, grads, owner, on, size, root):
    """torch's fused Adam on one flat buffer; ``size`` = lr / (1 - beta1^t) and ``root`` = sqrt(1 - beta2^t) of every member."""
    g = torch.cat([x.reshape(-1) for x in grads])
    owner = owner.int()  # kept in a byte: this step is bound by the memory it reads
    on, size, root = on[owner], size[owner], root[owner]
    m_new = BETA1 * m + (1 - BETA1) * g
    v_new = BETA2 * v + (1 - BETA2) * (g * g)
    new = flat - size * m_new / (v_new.sqrt() / root + EPS)
    new, m_new, v_new = (torch.where(on, a, b) for a, b in ((new, flat), (m_new, m), (v_new, v)))
    flat.copy_(new), m.copy_(m_new), v.copy_(v_new)
    return new


# ---- replay: rows and a tree of priorities, 32 to a node (a cache line). A draw reads some 120 numbers, whatever the buffer holds -----------
KERNELS = """  // compile_kernel passes Python ints as 32 bits; products run in 64 through i, k and b
#define FAN 32
template <typename T> __device__ int descend(const T* v, double& target) {
  // First entry whose running sum reaches the target; if rounding left it out of reach, the last entry that weighs anything.
  // The whole node is asked for before any of it is used: waiting for one entry at a time took four times as long.
  double x[FAN];
  #pragma unroll
  for (int j = 0; j < FAN; ++j) x[j] = v[j];
  int found = -1, solid = 0;
  #pragma unroll
  for (int j = 0; j < FAN; ++j) {
    if (x[j] > 0) { solid = j; if (found < 0 && x[j] >= target) found = j; }
    if (found < 0) target -= x[j];
  }
  if (found >= 0) return found;
  target = 1e300;
  return solid;
}
__device__ double total(const float* v) {
  double sum = 0;
  for (int j = 0; j < FAN; j += 4) { float4 x = *(const float4*)(v + j); sum += (double)x.x + x.y + x.z + x.w; }
  return sum;
}
__device__ double total(const double* v) {
  double sum = 0;
  for (int j = 0; j < FAN; j += 2) { double2 x = *(const double2*)(v + j); sum += x.x + x.y; }
  return sum;
}
extern "C" __global__ void replay_sample(const float* leaf, const double* low, const double* mid, const double* top, const float* rows, const float* u,
                                         const long* slot, const long* last, long* index, float* batch, int arms, int chunk, int size, int tops, int width) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)arms * size) return;
  long k = i / size, b = i % size, first = k * tops;
  double sum = 0;
  for (int j = 0; j < tops; ++j) sum += top[first + j];
  double target = (double)u[(k * chunk + slot[0]) * size + b] * sum;
  int root = 0;
  while (root < tops - 1 && top[first + root] < target && top[first + root + 1] > 0) target -= top[first + root++];
  long at = first + root;
  at = at * FAN + descend(mid + at * FAN, target);
  at = at * FAN + descend(low + at * FAN, target);
  at = at * FAN + descend(leaf + at * FAN, target);
  first *= FAN * FAN * FAN;
  if (at > first + last[k]) at = first + last[k];
  index[i] = at - first;
  const float* from = rows + at * width;
  float* into = batch + i * width;
  int j = 0;
  for (; j + 16 <= width; j += 16) {  // again: ask for many, then wait once
    float x[16];
    #pragma unroll
    for (int l = 0; l < 16; ++l) x[l] = from[j + l];
    #pragma unroll
    for (int l = 0; l < 16; ++l) into[j + l] = x[l];
  }
  for (; j < width; ++j) into[j] = from[j];
}
// One block per arm, one thread per row. Of rows drawn twice the later one's priority stays.
extern "C" __global__ void replay_write(float* leaf, double* low, double* mid, double* top, const long* index, const float* priority, const float* on, int size, int tops) {
  __shared__ int drawn[1024];
  long k = blockIdx.x, b = threadIdx.x;
  if (on[k] == 0) return;
  long first = k * tops;
  int mine = index[k * size + b];
  drawn[b] = mine;
  __syncthreads();
  bool later = false;
  for (int j = b + 1; j < size; ++j) later |= drawn[j] == mine;
  long at = first * FAN * FAN * FAN + mine;
  if (!later) leaf[at] = priority[k * size + b];
  __syncthreads();
  at /= FAN; low[at] = total(leaf + at * FAN);
  __syncthreads();
  at /= FAN; mid[at] = total(low + at * FAN);
  __syncthreads();
  at /= FAN; top[at] = total(mid + at * FAN);
}
"""


class StackedTD7:
    def __init__(self, arms, inits, state_dim, action_dim, want_dim, capacity, max_episode_steps, *, batch_size=256, zs_dim=256, hidden_dim=256,
                 gamma=0.99, lr=3e-4, alpha_lr=1e-3, target_sigma=0.1, target_noise=0.2, noise_clip=0.5, lap_alpha=0.4, min_priority=1.0,
                 table_rows=None, compile=True, compile_options=None):
        """``inits``: per arm, a dict of the seven networks' state dicts as the single trainer names them. ``table_rows``: the most wants a table
        given to ``set_wants`` will have; the tables start as the 2 * coords signed coordinates, up then down."""
        assert all(a.target_update_rate % 2 == a.encoder_update_rate % 2 == a.encoder_update_rate % a.target_update_rate == 0 for a in arms)
        self.arms, self.K, self.batch_size = arms, len(arms), batch_size
        self.state_dim, self.action_dim, self.want_dim = state_dim, action_dim, want_dim
        self.gamma, self.lr, self.alpha_lr, self.lap_alpha, self.min_priority = gamma, lr, alpha_lr, lap_alpha, min_priority
        self.target_noise, self.noise_clip = target_noise, noise_clip
        self.target_entropy = action_dim * float(np.log(target_sigma))
        self.layouts = layouts(state_dim, action_dim, want_dim, zs_dim, hidden_dim)
        self.device = device = torch.device("cuda")
        K, coords, f32 = self.K, want_dim - 1, dict(device=device, dtype=torch.float32)
        self.row_dim = 2 * state_dim + action_dim + coords + 2  # state | action | next state | change | reward | not done
        self.tops = -(-capacity // FAN**3)
        self.capacity = self.tops * FAN**3
        size, self.rng = batch_size, [torch.Generator(device).manual_seed(a.seed) for a in arms]

        S = self.S = {}
        for net in NETS:
            members = self._members(net)
            S[net] = torch.zeros(members * self.layouts[kind(net)][1], **f32)
        for net in OPTIMIZED:
            S[net + "_m"], S[net + "_v"] = torch.zeros_like(S[net]), torch.zeros_like(S[net])
            S[net + "_owner"] = owners(self.layouts[net][0], self._members(net), K).to(device)
        for name, start in (("log_alpha", 0.0), ("log_alpha_m", 0.0), ("log_alpha_v", 0.0), ("max_priority", 1.0), ("running_max", -1e8),
                            ("running_min", 1e8), ("max_target", 0.0), ("min_target", 0.0)):
            S[name] = torch.full((K,), start, **f32)
        S["change_scale"] = torch.ones(K, coords, **f32)
        S["metrics"] = torch.zeros(K, len(METRICS), **f32)
        S["mean_target"] = torch.tensor([a.mean_target for a in arms], device=device)
        S["become"] = torch.tensor([a.become for a in arms], device=device)
        # Per slot of the chunk: on, lr / (1 - b1^t), sqrt(1 - b2^t) for the critic, the same two for the actor, alpha's lr / (1 - b1^t), and the first
        # three again for the encoder and whether the actor learns, which differ from the critic's only where critic_repeat > 1.
        S["schedule"] = torch.zeros(CHUNK, 10, K, **f32)
        S["slot"] = torch.zeros(1, dtype=torch.long, device=device)
        S["u"] = torch.zeros(K, CHUNK, size, **f32)
        S["noise"], S["eps"] = (torch.zeros(K, CHUNK, size, action_dim, **f32) for _ in range(2))
        S["wants"] = torch.zeros(K, CHUNK, 3, size, want_dim, **f32)
        S["batch"] = torch.zeros(K, size, self.row_dim, **f32)
        S["priority"] = torch.zeros(K, size, **f32)
        S["on"] = torch.zeros(K, **f32)

        self.rows = torch.zeros(K, self.capacity, self.row_dim, **f32)
        self.leaf = torch.zeros(K, self.capacity, **f32)
        self.low, self.mid, self.top = (torch.zeros(K, self.capacity // FAN**i, device=device, dtype=torch.float64) for i in (1, 2, 3))
        self.index = torch.zeros(K, size, dtype=torch.long, device=device)
        self.last = torch.zeros(K, dtype=torch.long, device=device)
        # The wants of the batches: per arm a table of unit vectors and the running sum of their shares.
        self.allocation = (torch.arange(1, 2 * coords + 1, **f32) / (2 * coords)).repeat(K, 1)
        signed = torch.cat([torch.eye(want_dim, **f32)[1:], -torch.eye(want_dim, **f32)[1:]])
        self.table = signed.repeat(K, 1, 1)
        if (table_rows or 0) > 2 * coords:
            more = table_rows - 2 * coords
            self.allocation, self.table = F.pad(self.allocation, (0, more), value=1.0), F.pad(self.table, (0, 0, 0, more))
        self.practise = torch.tensor([a.practise if a.play else 0.0 for a in arms], **f32)[:, None, None, None]
        self.between = torch.tensor([1 - a.bare for a in arms], **f32)[:, None, None, None]
        self.size = [0] * K
        self.scale_rows = [None] * K  # an arm's change_scale is taken from its first so many rows; None: from all, anew at every upload
        self.goals = [None] * K  # set_goals
        self.steps, self.actor_steps = [0] * K, [0] * K
        self.staging = torch.zeros(K, max_episode_steps, self.row_dim, pin_memory=True)
        self.staging_np = self.staging.numpy()
        self.logs = []

        for k, init in enumerate(inits):
            for net in NETS:
                self._write(net, k, init[net])

        sizes = [self.layouts["encoder"][0]["zsa1.weight"][0], self.layouts["actor"][1]]  # the encoder's zs half, then the actor
        self._policy_device = torch.zeros(K, sum(sizes), **f32)
        self._policy_host = torch.zeros(K, sum(sizes), pin_memory=True)
        self.policy_np = self._policy_host.numpy()

        self._sample = torch.cuda._compile_kernel(KERNELS, "replay_sample")
        self._store = torch.cuda._compile_kernel(KERNELS, "replay_write")
        self.turns = any(a.play and a.become for a in arms)  # without practice both drawn selves are the pay self, and nothing can turn
        core = self._core
        if compile:
            configure_compile_cache()
            options = {"triton.cudagraphs": False, "max_pointwise_cat_inputs": 16, **(compile_options or {})}
            core = torch.compile(core, fullgraph=True, dynamic=False, options=options)
        self._update = core
        self._more_state()
        self.graph = self._capture()
        self.refresh_policy()

    def _members(self, net):
        return 2 * self.K if kind(net) == "critic" else self.K

    # ---- replay ------------------------------------------------------------------------------------------------------------------------
    def append(self, counts):
        """Upload ``counts[k]`` staged rows of every arm; they get the arm's present maximal priority, as in LAP's add()."""
        s, a = self.state_dim, self.action_dim
        for k, n in enumerate(counts):
            if not n:
                continue
            at, self.size[k] = self.size[k], self.size[k] + n
            assert self.size[k] <= self.capacity, "replay does not wrap"
            self.rows[k, at : at + n].copy_(self.staging[k, :n], non_blocking=True)
            self.leaf[k, at : at + n] = self.S["max_priority"][k]
            rows = self.rows[k, : min(self.size[k], self.scale_rows[k] or self.size[k])]
            self.S["change_scale"][k].copy_(rows[:, -2].std() / rows[:, 2 * s + a : -2].square().mean(0).sqrt().clamp(min=1e-6))
        self._replant()
        torch.cuda.synchronize()  # the staging buffer is the caller's again

    def _replant(self):
        for below, above in ((self.leaf, self.low), (self.low, self.mid), (self.mid, self.top)):
            above.copy_(below.view(self.K, -1, FAN).sum(-1, dtype=torch.float64))
        self.last.copy_(torch.tensor([max(n - 1, 0) for n in self.size]))

    def set_allocation(self, k, share):
        """Shares of the wants in arm k's table, from the next burst on."""
        total = np.cumsum(share).astype(np.float32)
        self.allocation[k] = float(total[-1])
        self.allocation[k, : len(total)].copy_(torch.from_numpy(total))

    def set_wants(self, k, table, share):
        """Replace arm k's table: unit vectors (rows, 1 + coords) and their shares. With practise = bare = 1 every want of a batch is one of them."""
        assert len(table) == len(share) <= self.table.shape[1]
        self.table[k].zero_()
        self.table[k, : len(table)].copy_(torch.from_numpy(np.asarray(table, np.float32)))
        self.set_allocation(k, share)

    def set_goal(self, k, want):
        """From the next burst on arm k's batches know one goal, a unit vector (1 + coords,): in td7_one_rule_v3's shares half of their wants are pay, a
        quarter the goal, a quarter between the two; if the goal is pay itself, all are pay."""
        self.table[k] = torch.from_numpy(np.asarray(want, np.float32)).to(self.device)  # whichever row is drawn
        self.practise[k] = 0.0 if want[0] == 1 else self.arms[k].practise

    def set_goals(self, k, goals):
        """Arm k's own goal for every update of the next burst: unit vectors (updates, 1 + coords), any mixtures. The shares are set_goal's: half pay, a
        quarter the goal, a quarter between the two; all pay where the goal is pay."""
        self.goals[k] = torch.from_numpy(np.asarray(goals, np.float32)).to(self.device)

    # ---- random numbers ------------------------------------------------------------------------------------------------------------------
    def draw_wants(self, u):
        """(arms, slots, selves, 3, n) uniforms -> unit wants: pay, wants of the table, and the rays between them."""
        practise = (u[..., 0, :] < self.practise).float()
        angle = practise * torch.where(u[..., 1, :] < self.between, u[..., 1, :] / self.between, 1.0) * (math.pi / 2)
        row = torch.searchsorted(self.allocation, (u[..., 2, :] * self.allocation[:, -1, None, None, None]).flatten(1))
        row = row.clamp(max=self.table.shape[1] - 1)
        want = self.table.gather(1, row[..., None].expand(-1, -1, self.want_dim)).view(*angle.shape, self.want_dim) * angle.sin()[..., None]
        want[..., 0] += torch.where(angle < math.pi / 2, angle.cos(), 0.0)
        return want

    def goal_wants(self, u, goal, practise, between):
        """(slots, selves, 3, n) uniforms and one goal per slot -> unit wants. A goal may hold pay itself, so what lies between is brought back to length 1."""
        practise = (u[:, :, 0] < practise) & (goal[:, 0] < 1)[:, None, None]
        angle = practise * torch.where(u[:, :, 1] < between, u[:, :, 1] / between, 1.0) * (math.pi / 2)
        want = goal[:, None, None] * angle.sin()[..., None]
        want[..., 0] += torch.where(angle < math.pi / 2, angle.cos(), 0.0)
        return want / want.norm(dim=-1, keepdim=True)

    def _draw(self, active):
        S, size = self.S, self.batch_size
        u = torch.zeros(self.K, CHUNK, 3, 3, size, device=self.device)
        for k in active:
            g = self.rng[k]
            S["u"][k].uniform_(generator=g), S["noise"][k].normal_(generator=g), S["eps"][k].normal_(generator=g)
            u[k].uniform_(generator=g)
        S["wants"].copy_(self.draw_wants(u))
        for k in active:
            if self.goals[k] is not None:
                update = torch.arange(self.first[k], self.first[k] + CHUNK, device=self.device).clamp(0, len(self.goals[k]) - 1)  # clamped: slots the arm sits out
                S["wants"][k] = self.goal_wants(u[k], self.goals[k][update], self.arms[k].practise, 1 - self.arms[k].bare)

    # ---- the update, all arms ------------------------------------------------------------------------------------------------------------
    def _core(self, S, update_actor):
        tables = {name: table for name, (table, _) in self.layouts.items()}
        net = {name: views(S[name], tables[kind(name)], self._members(name)) for name in NETS}
        at = lambda x: x.index_select(1, S["slot"]).squeeze(1)
        plan = S["schedule"].index_select(0, S["slot"]).squeeze(0)
        on, encoder_on, actor_on = plan[0] > 0, plan[6] > 0, plan[9] > 0
        s, a, K, n = self.state_dim, self.action_dim, self.K, self.batch_size
        batch = S["batch"]
        state, action, next_state = batch[..., :s], batch[..., s : s + a], batch[..., s + a : 2 * s + a]
        change, reward, not_done = batch[..., 2 * s + a : -2], batch[..., -2:-1], batch[..., -1:]

        # Encoder. A broken row holds no transition to learn.
        def encoder_loss(p):
            with torch.no_grad():
                next_zs = zs_net(p, next_state)
            loss = ((zsa_net(p, zs_net(p, state), action) - next_zs).square() * not_done).mean((1, 2))
            return loss.sum(), loss

        grads, (_, encoder_losses) = torch.func.grad_and_value(encoder_loss, has_aux=True)(net["encoder"])
        adam(S["encoder"], S["encoder_m"], S["encoder_v"], grads, S["encoder_owner"], encoder_on, plan[7], plan[8])

        # Critic
        p, o, q = at(S["wants"]).unbind(1)
        noise = (at(S["noise"]) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
        felt = torch.cat([reward, change * S["change_scale"][:, None]], 2)
        read = lambda x: torch.where(S["mean_target"][:, None], x.mean(1), x.amin(1))  # (arms, 2, batch) -> (arms, batch)

        def continued(state2, zs2, want, smoothing):
            action2 = (actor_net(net["actor_target"], state2, zs2, want)[0] + smoothing).clamp(-1, 1)
            return critic_net(net["critic_target"], state2, action2, zsa_net(net["fixed_encoder_target"], zs2, action2), zs2, want)

        zs2 = zs_net(net["fixed_encoder_target"], next_state)
        if self.turns:  # the next state continued as self p (first half) and as self o (second half), same smoothing noise
            twice = lambda x: x.repeat(1, 2, 1)
            psi2 = continued(twice(next_state), twice(zs2), torch.cat([p, o], 1), twice(noise))
            stay, turn = read(judge(psi2[:, :, :n], p)), read(judge(psi2[:, :, n:], p))
            become = (turn > stay) & S["become"][:, None]
            psi2 = torch.where(become[:, None, :, None], psi2[:, :, n:], psi2[:, :, :n])
            pay = (p[..., 0] > 0.99999).float()
            count = pay.sum(1).clamp(min=1)
            became, gain = (become * pay).sum(1) / count, ((turn - stay).clamp(min=0) * pay).sum(1) / count
        else:
            psi2 = continued(next_state, zs2, p, noise)
            became = gain = torch.zeros_like(S["max_target"])
        q_next = torch.stack([read(judge(psi2, p)), read(judge(psi2, q))], 1)  # (arms, 2 judges, batch)
        q_next = torch.minimum(torch.maximum(q_next, S["min_target"][:, None, None]), S["max_target"][:, None, None])
        felt = torch.stack([(felt * p).sum(2), (felt * q).sum(2)], 1)
        q_target = felt + not_done.transpose(1, 2) * self.gamma * q_next
        fixed_zs = zs_net(net["fixed_encoder"], state)
        fixed_zsa = zsa_net(net["fixed_encoder"], fixed_zs, action)

        def critic_loss(params):
            psi = critic_net(params, state, action, fixed_zsa, fixed_zs, p)
            value = torch.stack([judge(psi, p), judge(psi, q)], 1)  # (arms, 2 judges, 2 critics, batch)
            td = (value - q_target[:, :, None]).abs()
            loss = 0.5 * (lap_huber(td[:, 0], self.min_priority) + lap_huber(td[:, 1], self.min_priority))
            return loss.sum(), (loss, td, value[:, 0].mean((1, 2)))

        grads, (_, (critic_losses, td, q_mean)) = torch.func.grad_and_value(critic_loss, has_aux=True)(net["critic"])
        new_critic = adam(S["critic"], S["critic_m"], S["critic_v"], grads, S["critic_owner"], on, plan[1], plan[2])
        keep = lambda name, new: S[name].copy_(torch.where(on, new, S[name]))
        priority = td.amax((1, 2)).clamp(min=self.min_priority).pow(self.lap_alpha)
        S["priority"].copy_(priority)
        keep("max_priority", torch.maximum(S["max_priority"], priority.amax(1)))
        keep("running_max", torch.maximum(S["running_max"], q_target.amax((1, 2))))
        keep("running_min", torch.minimum(S["running_min"], q_target.amin((1, 2))))
        S["on"].copy_(plan[0])
        first = torch.stack([encoder_losses, critic_losses, q_mean], 1)
        if not update_actor:
            S["slot"].add_(1)
            return

        # Actor, judged by the critic just updated, and alpha
        eps, alpha = at(S["eps"]), S["log_alpha"].exp()
        critic, judge_encoder, judge_zs = self._judge(S, net, new_critic, state, fixed_zs)

        def actor_loss(params):
            mu, log_std = actor_net(params, state, fixed_zs, p)
            action = mu + log_std.exp() * eps
            psi = critic_net(critic, state, action, zsa_net(judge_encoder, judge_zs, action), judge_zs, p)
            loss = -judge(psi, p).mean((1, 2)) - alpha * log_std.sum(-1).mean(1)
            return loss.sum(), (loss, log_std)

        grads, (_, (actor_losses, log_std)) = torch.func.grad_and_value(actor_loss, has_aux=True)(net["actor"])
        new_actor = adam(S["actor"], S["actor_m"], S["actor_v"], grads, S["actor_owner"], actor_on, plan[3], plan[4])
        entropy = actor_net(views(new_actor, tables["actor"], K), state, fixed_zs, p)[1].sum(-1)
        g = -(alpha[:, None] * (self.target_entropy - entropy)).mean(1)  # the loss is exp(log_alpha) * (...), its own derivative
        m, v = BETA1 * S["log_alpha_m"] + (1 - BETA1) * g, BETA2 * S["log_alpha_v"] + (1 - BETA2) * g * g
        new = S["log_alpha"] - plan[5] * m / (v.sqrt() / plan[4] + EPS)
        for name, x in (("log_alpha", new), ("log_alpha_m", m), ("log_alpha_v", v)):
            S[name].copy_(torch.where(actor_on, x, S[name]))
        sigma = log_std.exp()
        rest = torch.stack([actor_losses, sigma.mean((1, 2)), sigma.amin((1, 2)), sigma.amax((1, 2)), became, gain], 1)
        S["metrics"].copy_(torch.where(on[:, None], torch.cat([first, rest], 1), S["metrics"]))
        S["slot"].add_(1)

    def _judge(self, S, net, new_critic, state, fixed_zs):
        """The critic the actor climbs, and the encoder it reads: here the one just updated."""
        return views(new_critic, self.layouts["critic"][0], 2 * self.K), net["fixed_encoder"], fixed_zs

    def _more_state(self):
        """What a variant adds to ``S`` before the update is captured."""

    def _has_turn(self, k, t):
        """Whether a variant does something of its own (``_turn``) for arm k after its update t, an even one, and before any copy due then."""
        return False

    def _draw_rows(self):
        """Rows for the present slot into ``S["batch"]``, their places into ``index``."""
        S, n = self.S, self.K * self.batch_size
        self._sample(grid=(-(-n // 32), 1, 1), block=(32, 1, 1), args=[  # small blocks: the reads scatter, so they need many SMs' load units
            self.leaf, self.low, self.mid, self.top, self.rows, S["u"], S["slot"], self.last, self.index, S["batch"],
            self.K, CHUNK, self.batch_size, self.tops, self.row_dim])

    def _pair(self):
        for update_actor in (False, True):
            self._draw_rows()
            self._update(self.S, update_actor)
            self._store(grid=(self.K, 1, 1), block=(self.batch_size, 1, 1), args=[
                self.leaf, self.low, self.mid, self.top, self.index, self.S["priority"], self.S["on"], self.batch_size, self.tops])

    def _capture(self, warmup=2):
        """Record one pair of updates. Every arm sits the warmup out, so it changes nothing but the slot counter."""
        self.S["schedule"].zero_()
        self.S["schedule"][:, 1:] = 1.0
        self.S["schedule"][:, [6, 9]] = 0
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                self._pair()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._pair()
        stream.synchronize()
        self.S["slot"].zero_()
        return graph

    # ---- bursts --------------------------------------------------------------------------------------------------------------------------
    def _slots(self, counts):
        """(slots, arms) bool: which arm takes which slot. Even slots update the critic only, odd ones the actor too, as the arm's own count has it."""
        late = [t % 2 for t in self.steps]  # an arm whose next update is an even one waits one slot
        total = max((late[k] + n for k, n in enumerate(counts) if n), default=0)
        total += total % 2
        slot = np.arange(total)[:, None]
        return (slot >= np.array(late)) & (slot < np.array(late) + np.array(counts))

    def train(self, counts):
        """``counts[k]`` updates of arm k."""
        taken, late = self._slots(counts), [t % 2 for t in self.steps]
        for start in range(0, len(taken), CHUNK):
            chunk = taken[start : start + CHUNK]
            self.first = [start - wait for wait in late]  # which update of its burst an arm takes in the chunk's first slot
            self._draw(np.flatnonzero(chunk.any(0)))
            schedule, copies, wanted, turns = np.ones((CHUNK, 10, self.K), np.float32), {}, {}, {}
            schedule[:, [0, 6, 9]] = 0
            for i, row in enumerate(chunk):
                for k in np.flatnonzero(row):
                    self.steps[k] += 1
                    t, repeat = self.steps[k], self.arms[k].critic_repeat
                    schedule[i, :3, k] = 1, self.lr / (1 - BETA1**t), math.sqrt(1 - BETA2**t)
                    if t % repeat == 0:
                        t2 = t // repeat
                        schedule[i, 6:9, k] = 1, self.lr / (1 - BETA1**t2), math.sqrt(1 - BETA2**t2)
                    if t % (2 * repeat) == 0:
                        self.actor_steps[k] += 1
                        t2 = self.actor_steps[k]
                        schedule[i, 9, k] = 1
                        schedule[i, 3:6, k] = self.lr / (1 - BETA1**t2), math.sqrt(1 - BETA2**t2), self.alpha_lr / (1 - BETA1**t2)
                    if t % self.arms[k].target_update_rate == 0:
                        copies.setdefault(i, []).append((k, t % self.arms[k].encoder_update_rate == 0))
                    if self._has_turn(k, t):
                        turns.setdefault(i, []).append(k)
                    if t % 500 == 0:
                        wanted.setdefault(i, []).append((k, t))
            self.S["schedule"].copy_(torch.from_numpy(schedule))
            self.S["slot"].zero_()
            for i in range(1, len(chunk), 2):
                self.graph.replay()
                if i in turns:
                    self._turn(turns[i])
                if i in copies:
                    self.hard_update(copies[i])
                if i in wanted:
                    S = self.S
                    self.logs.append((wanted[i], torch.cat([S["metrics"], S["max_target"][:, None], S["min_target"][:, None], S["log_alpha"].exp()[:, None]], 1)))

    @torch.no_grad()
    def hard_update(self, which):
        """[(arm, refresh the encoder the nets read?)]. Targets always move together with the encoder their weights were trained on."""
        S = self.S
        for group in (which, [x for x in which if x[1]]):
            arms = [k for k, _ in group]
            if not arms:
                continue
            pairs = [("fixed_encoder", "encoder")]
            if group is which:
                pairs = [("actor_target", "actor"), ("critic_target", "critic"), ("fixed_encoder_target", "fixed_encoder")]
                pairs += [("max_target", "running_max"), ("min_target", "running_min")]
                S["max_priority"][arms] = self.leaf.amax(1)[arms]
            for target, source in pairs:
                if len(arms) == self.K:
                    S[target].copy_(S[source])
                    continue
                if source not in NETS:
                    S[target][arms] = S[source][arms]
                    continue
                table, members = self.layouts[kind(target)][0], self._members(target)
                into, out_of = ([x.view(self.K, -1)[k] for x in views(S[name], table, members) for k in arms] for name in (target, source))
                torch._foreach_copy_(into, out_of)

    def pop_logs(self):
        """[(arm, its update count, {name: value})] since the last call."""
        names, out = (*METRICS, "max_target", "min_target", "alpha"), []
        for wanted, values in self.logs:
            values = values.tolist()
            out += [(k, t, dict(zip(names, values[k]))) for k, t in wanted]
        self.logs = []
        return out

    def refresh_policy(self):
        """Weights that act: the fixed encoder's zs half, then the actor, per arm, as ``hc_lives.c`` reads them."""
        parts = views(self.S["fixed_encoder"], self.layouts["encoder"][0], self.K)[:6] + views(self.S["actor"], self.layouts["actor"][0], self.K)
        torch.cat([x.flatten(1) for x in parts], 1, out=self._policy_device)
        self._policy_host.copy_(self._policy_device)

    # ---- one arm in the single trainer's own format ----------------------------------------------------------------------------------------
    def _named(self, net, k, source=None):
        """Views of arm k under the single trainer's parameter names, in its order: [(name, how, parts)]. A critic's parts are its twins', each a list of
        the blocks its rows lie in."""
        flat = self.S[source or net]
        table = self.layouts[kind(net)][0]
        a = self.action_dim
        if kind(net) == "critic":
            view = {name: x.view(self.K, -1, x.shape[1], x.shape[2])[k] for name, x in zip(table, views(flat, table, 2 * self.K))}
            twins = {name: x[0].chunk(2, 1) if name.endswith("_both.weight") else x.unbind(0) for name, x in view.items()}
            rows = {"q0.weight": ["q0_both.weight"], "q0.bias": ["q0_both.bias"], "q1.weight": ["q1.weight", "q1_both.weight"]}
            names = [f"q{i}.{part}" for i in range(4) for part in ("weight", "bias")]
            return [(name, "critic", [[twins[block][twin] for block in rows.get(name, [name])] for twin in range(2)]) for name in names]
        mine = {name: view[k] for name, view in zip(table, views(flat, table, self.K))}
        out = [(name, "plain", [view]) for name, view in mine.items() if not name.startswith("head")]
        if kind(net) == "actor":
            for name, at in (("l3", slice(0, a)), ("l3_logstd", slice(a, 2 * a))):
                out += [(f"{name}.{part}", "plain", [mine[f"head.{part}"][:, at]]) for part in ("weight", "bias")]
        return out

    @staticmethod
    def _export(name, how, parts):
        bias = name.endswith("bias")
        if how == "plain":
            return parts[0][0].clone() if bias else parts[0].T.contiguous().clone()
        parts = [torch.cat(blocks) for blocks in parts]
        if name.startswith("q0"):  # one fused layer there
            return torch.cat([part[0] if bias else part.T for part in parts])
        return torch.stack(parts)

    @torch.no_grad()
    def _write(self, net, k, state, source=None):
        for name, how, parts in self._named(net, k, source):
            value = state[name].to(self.device)
            if how == "critic":
                pieces = value.chunk(2) if name.startswith("q0") else value.unbind(0)
            else:
                pieces = [value]
            for part, piece in zip(parts, pieces):
                if name.endswith("bias"):
                    piece = piece.reshape(1, -1)
                elif how == "plain" or name.startswith("q0"):
                    piece = piece.T
                blocks = part if how == "critic" else [part]
                torch._foreach_copy_(blocks, list(piece.split([len(block) for block in blocks])))

    def state_dict(self, net, k, source=None):
        return {name: self._export(name, how, parts) for name, how, parts in self._named(net, k, source)}

    SCALARS = ("log_alpha", "max_priority", "running_max", "running_min", "max_target", "min_target", "change_scale")

    def dump(self, k, replay=True):
        """Everything arm k has learnt and remembers, in the format of benchmarks/practice_price/own_fork.py (plus the generator)."""
        moments = []
        for net in OPTIMIZED:
            count = self.actor_steps[k] if net == "actor" else self.steps[k]
            for (_, m), (_, v) in zip(self.state_dict(net, k, net + "_m").items(), self.state_dict(net, k, net + "_v").items()):
                moments += [m, v, torch.tensor(float(count))]
        moments += [self.S["log_alpha_m"][k].clone(), self.S["log_alpha_v"][k].clone(), torch.tensor(float(self.actor_steps[k]))]
        scalars = {name: self.S[name][k].clone() for name in self.SCALARS} | {"allocation": self.allocation[k].clone()}
        n = self.size[k] if replay else 0
        return dict(nets={net: self.state_dict(net, k) for net in NETS}, moments=moments, scalars=scalars, storage=self.rows[k, :n].cpu(),
                    priority=self.leaf[k, :n].cpu(), steps=self.steps[k], generator=self.rng[k].get_state(), table=self.table[k].clone())

    @torch.no_grad()
    def load(self, k, saved, *, replay=True, generator=True):
        """``replay=False`` keeps the arm's rows and priorities and takes only what was learnt; ``generator=False`` keeps its random numbers."""
        for net in NETS:
            self._write(net, k, saved["nets"][net])
        moments = iter(saved["moments"])
        for net in OPTIMIZED:
            names = [name for name, _, _ in self._named(net, k)]
            triples = {name: (next(moments), next(moments), next(moments)) for name in names}
            for i, part in enumerate("mv"):
                self._write(net, k, {name: triple[i] for name, triple in triples.items()}, f"{net}_{part}")
        m, v, count = moments
        self.S["log_alpha_m"][k], self.S["log_alpha_v"][k] = m, v
        self.steps[k], self.actor_steps[k] = int(saved["steps"]), int(count)
        assert self.actor_steps[k] == self.steps[k] // 2
        for name in self.SCALARS:
            self.S[name][k] = saved["scalars"][name].to(self.device)
        allocation = saved["scalars"]["allocation"].to(self.device)
        self.allocation[k] = allocation[-1]
        self.allocation[k, : len(allocation)] = allocation
        if "table" in saved:
            self.table[k, : len(saved["table"])] = saved["table"].to(self.device)
        if replay:
            n = self.size[k] = len(saved["storage"])
            assert n <= self.capacity
            self.rows[k].zero_(), self.leaf[k].zero_()
            self.rows[k, :n], self.leaf[k, :n] = saved["storage"].to(self.device), saved["priority"].to(self.device)
        if generator and "generator" in saved:
            self.rng[k].set_state(saved["generator"])
        self._replant()
        self.refresh_policy()
