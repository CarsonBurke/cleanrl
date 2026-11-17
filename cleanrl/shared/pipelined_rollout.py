"""Rollout that overlaps policy and bookkeeping with MuJoCo physics, bit-identically.

Why
---
A sequential rollout step is ``act(all envs) -> physics(all envs) -> bookkeeping``
on one thread, so the actor, the Beta draw, ``step_wait``'s Gymnasium
bookkeeping and normalization all sit idle-core time in front of or behind the
physics. Here the envs are split into groups (default 2), each a separate
``NativeMujocoVectorEnv`` stepped asynchronously on ONE shared worker pool
(``step_submit``/``step_collect``, ``cleanrl_pool_submit``/``_wait``). The pool
steps group g while the main thread finishes group g-1 and computes its next
actions; the pool never waits on Python unless that service takes longer than
a group's physics. No Python helper thread exists, so there is no GIL handoff.

Why the result is bit-identical to the sequential loop
-------------------------------------------------------
- Physics, rewards, terminations, truncations, episode statistics and
  autoresets are per env; which thread steps an env does not change its result.
- ``VectorObsNorm``/``VectorRewardNorm`` keep independent statistics per env row
  (elementwise FP64 math, no cross-env reduction), so a normalizer per group is
  the full normalizer's rows. ``SplitObsNorm``/``SplitRewardNorm`` expose them
  as one object of the full width (``rows=`` updates route to their group).
- ``numpy.random.Generator.beta`` consumes its stream element by element in C
  order of the (N, act) parameters, i.e. env-major. Drawing group 0's rows,
  then group 1's, ... each step consumes the same stream in the same order.
  The schedule below keeps that order: groups' actions are drawn 0, 1, ...,
  K-1 for step t before any group's for step t + 1.
- ``infos`` are merged into exactly SyncVectorEnv's per-key layout (missing
  keys are filled with SyncVectorEnv's own defaults: zeros/None, mask False).
  ``tests/test_pipelined_rollout.py`` asserts all of this bitwise against the
  sequential loop over hundreds of steps, with staggered warmup, truncations,
  terminations and weight reloads.

Schedule (K groups, steady state, step t)::

    pool:  phys_0(t) | phys_1(t) | ... | phys_K-1(t) | phys_0(t+1) ...
    main:  while phys_g(t) runs: finish_{g-1}(t), normalize, act_{g-1}(t+1)

``step(prefetch=True)`` ends with group 0's physics for t + 1 already running
on actions from the CURRENT policy. Pass ``prefetch=False`` on the last step
before the policy changes (end of a rollout); ``step`` then leaves nothing in
flight, and the next call starts from the new policy.

Usage (trainer loop; ``tests/test_pipelined_rollout.py`` runs exactly this)::

    envs = make_split_mujoco_vector_env(env_id, N, num_groups=2, num_threads=8)
    obs_norm = SplitObsNorm(envs.group_sizes, obs_shape)
    rew_norm = SplitRewardNorm(envs.group_sizes, gamma)
    policy = GroupedBetaPolicy(actor, rng, envs.bounds, act_dim, low, high)
    warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm,
                            act_fn=lambda o: policy.full(o)[1], ...)
    rollout = PipelinedRollout(envs, policy, obs_norm, rew_norm)
    rollout.start(warm.next_obs)
    for iteration ...:
        for step in range(T):
            tr = rollout.step(prefetch=step < T - 1)
        actor.load(new_weights)   # safe: nothing in flight after prefetch=False
"""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from cleanrl.shared.mujoco_env import NativeMujocoVectorEnv, make_mujoco_vector_env
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm


def merge_infos(parts):
    """SyncVectorEnv-layout infos of the concatenation of ``(infos, num_envs)`` parts."""
    keys = list(dict.fromkeys(key for infos, _ in parts for key in infos))
    merged = {}
    for key in keys:
        template = next(infos[key] for infos, _ in parts if key in infos)
        pieces = []
        for infos, count in parts:
            if key in infos:
                pieces.append(infos[key])
            elif template.dtype == object:
                pieces.append(np.full(count, None, dtype=object))
            else:  # SyncVectorEnv's numeric default and every "_key" presence mask
                pieces.append(np.zeros(count, dtype=template.dtype))
        merged[key] = np.concatenate(pieces)
    return merged


def _split(bounds, values):
    return [values[begin:end] for begin, end in bounds]


def _split_infos(bounds, infos):
    return [{key: value[begin:end] for key, value in infos.items()} for begin, end in bounds]


def _bounds(sizes):
    edges = np.cumsum((0,) + tuple(sizes))
    return [(int(edges[i]), int(edges[i + 1])) for i in range(len(sizes))]


class SplitObsNorm:
    """A ``VectorObsNorm`` of all envs, stored as one normalizer per group."""

    def __init__(self, sizes, obs_shape, **kwargs):
        self.bounds = _bounds(sizes)
        self.groups = [VectorObsNorm(size, obs_shape, **kwargs) for size in sizes]
        self.num_envs = self.bounds[-1][1]

    def normalize(self, obs, rows=None, out_dtype=np.float32):
        if rows is None:
            return np.concatenate([norm.normalize(part, out_dtype=out_dtype)
                                   for norm, part in zip(self.groups, _split(self.bounds, obs))])
        index = np.arange(self.num_envs)[rows]
        if index.ndim == 0:  # VectorObsNorm's NumPy path cannot take a bare int row either
            raise TypeError("rows must be a slice or an integer array, e.g. slice(i, i + 1)")
        obs = np.asarray(obs)
        out = None
        for norm, (begin, end) in zip(self.groups, self.bounds):
            mine = np.flatnonzero((index >= begin) & (index < end))
            if len(mine):
                part = norm.normalize(obs[mine], rows=index[mine] - begin, out_dtype=out_dtype)
                if out is None:
                    out = np.empty((len(index),) + part.shape[1:], dtype=part.dtype)
                out[mine] = part
        return out

    def normalize_step(self, raw_next_obs, terminations, truncations, infos):
        results = [norm.normalize_step(obs, terms, truncs, info) for norm, obs, terms, truncs, info in zip(
            self.groups, _split(self.bounds, raw_next_obs), _split(self.bounds, terminations),
            _split(self.bounds, truncations), _split_infos(self.bounds, infos))]
        return tuple(np.concatenate(column) for column in zip(*results))

    def _stat(name):
        return property(lambda self: np.concatenate([getattr(norm, name) for norm in self.groups]),
                        doc=f"Concatenated copy of every group's ``{name}`` (read-only).")

    means, variances, counts = _stat("means"), _stat("variances"), _stat("counts")
    del _stat


class SplitRewardNorm:
    """A ``VectorRewardNorm`` of all envs, stored as one normalizer per group."""

    def __init__(self, sizes, gamma, **kwargs):
        self.bounds = _bounds(sizes)
        self.groups = [VectorRewardNorm(size, gamma, **kwargs) for size in sizes]

    def normalize(self, rewards, terminations, out_dtype=np.float32):
        return np.concatenate([norm.normalize(r, t, out_dtype=out_dtype) for norm, r, t in zip(
            self.groups, _split(self.bounds, rewards), _split(self.bounds, terminations))])

    def _stat(name):
        return property(lambda self: np.concatenate([getattr(norm, name) for norm in self.groups]),
                        doc=f"Concatenated copy of every group's ``{name}`` (read-only).")

    returns, means, variances, counts = _stat("returns"), _stat("means"), _stat("variances"), _stat("counts")
    del _stat


class SplitVectorEnv:
    """Native env groups behind one sequential vector-env interface of all their envs.

    ``step`` runs the groups one after another on ``runner``'s pool (the main
    thread helps), so it is the plain sequential step; use it for warmup and
    resets. Rollouts use :class:`PipelinedRollout` over the same object.
    Env ``i`` of group g is global env ``bounds[g][0] + i`` and is reset with
    ``seed + bounds[g][0] + i``, as SyncVectorEnv seeds env i with ``seed + i``.
    """

    def __init__(self, groups):
        if not groups or not all(isinstance(group, NativeMujocoVectorEnv) for group in groups):
            raise ValueError("SplitVectorEnv needs one or more NativeMujocoVectorEnv groups")
        first = groups[0]
        if any(group.single_observation_space != first.single_observation_space
               or group.single_action_space != first.single_action_space for group in groups):
            raise ValueError("groups must share observation and action spaces")
        self.groups = list(groups)
        self.runner = first
        self.group_sizes = [group.num_envs for group in groups]
        self.bounds = _bounds(self.group_sizes)
        self.num_envs = self.bounds[-1][1]
        self.single_observation_space = first.single_observation_space
        self.single_action_space = first.single_action_space
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self.envs = [env for group in groups for env in group.envs]

    def reset(self, seed=None, options=None):
        if seed is not None and not isinstance(seed, (int, np.integer)):
            raise TypeError("SplitVectorEnv.reset takes an integer seed or None")
        parts = [group.reset(seed=None if seed is None else int(seed) + begin, options=options)
                 for group, (begin, _) in zip(self.groups, self.bounds)]
        return (np.concatenate([obs for obs, _ in parts]),
                merge_infos([(infos, group.num_envs) for (_, infos), group in zip(parts, self.groups)]))

    def step(self, actions):
        results = []
        for group, part in zip(self.groups, _split(self.bounds, actions)):
            group.step_submit(part, self.runner)
            results.append(group.step_collect())
        return _join(self.groups, results)

    def reset_at(self, index, **kwargs):
        for group, (begin, end) in zip(self.groups, self.bounds):
            if begin <= index < end:
                return group.reset_at(index - begin, **kwargs)
        raise IndexError(index)

    def close(self):
        # The runner last: the others' batches run on its workers.
        for group in self.groups[1:] + self.groups[:1]:
            group.close()


def _join(groups, results):
    obs, rewards, terms, truncs, infos = zip(*results)
    return (np.concatenate(obs), np.concatenate(rewards), np.concatenate(terms), np.concatenate(truncs),
            merge_infos([(info, group.num_envs) for info, group in zip(infos, groups)]))


def make_split_mujoco_vector_env(env_id, num_envs, *, num_groups=2, num_threads=8, capture_video=False,
                                 run_name=""):
    """A :class:`SplitVectorEnv` of ``num_groups`` native groups sharing one ``num_threads`` pool.

    Group 0 owns the pool (``num_threads`` workers counting the main thread,
    which helps whenever it waits); the other groups are created without
    helpers and never step on their own. ``num_envs`` must divide evenly.
    """
    if num_groups < 1 or num_envs % num_groups:
        raise ValueError("num_envs must split evenly into num_groups >= 1 groups")
    size = num_envs // num_groups
    groups = []
    try:
        for g in range(num_groups):
            groups.append(make_mujoco_vector_env(
                env_id, size, backend="native", num_threads=num_threads if g == 0 else 1,
                capture_video=capture_video and g == 0, run_name=run_name))
            if not isinstance(groups[-1], NativeMujocoVectorEnv):
                raise ValueError("pipelined rollouts need the native MuJoCo backend")
    except BaseException:
        for group in groups:
            group.close()
        raise
    return SplitVectorEnv(groups)


class GroupedBetaPolicy:
    """``act(observations, first) -> (native, action)`` for one env group of a population actor.

    ``actor.forward_rows`` evaluates the group's own weights; each group has its
    own fused Beta sampler (bound to that group's logits rows), all drawing from
    the one ``rng``. ``__call__`` returns the samplers' permanent buffers;
    :class:`PipelinedRollout` copies them out at once.
    """

    def __init__(self, actor, rng, bounds, act_dim, low, high):
        self.actor, self.rng = actor, rng
        self.bounds = list(bounds)
        self.samplers = {begin: make_beta_sampler(end - begin, act_dim, low, high) for begin, end in self.bounds}

    def __call__(self, observations, first):
        native, action = self.samplers[first](self.actor.forward_rows(observations, first), self.rng)
        if not np.isfinite(action).all():
            raise FloatingPointError("policy produced nonfinite actions")
        return native, action

    def full(self, observations):
        """All groups in order, as one (N, act) sample: the stream order of a sequential draw."""
        parts = [self(np.ascontiguousarray(observations[begin:end]), begin) for begin, end in self.bounds]
        return np.concatenate([native for native, _ in parts]), np.concatenate([action for _, action in parts])


@dataclass
class Transition:
    """One vector step of all envs, every array (N, ...) and owned by the caller."""

    observations: np.ndarray        # normalized observations the actions were drawn from
    native: np.ndarray              # Beta draws in [eps, 1 - eps]
    actions: np.ndarray             # rescaled actions sent to the envs
    raw_rewards: np.ndarray
    rewards: np.ndarray             # rew_norm.normalize(raw_rewards, terminations)
    terminations: np.ndarray
    truncations: np.ndarray
    next_observations: np.ndarray   # obs_norm.normalize_step(...)[0]
    transition_observations: np.ndarray  # obs_norm.normalize_step(...)[1]: truncation bootstraps
    infos: dict


class PipelinedRollout:
    """Software-pipelined vector steps over a :class:`SplitVectorEnv` (see module docstring).

    ``act(observations, first)`` maps one group's normalized observations
    (C-contiguous float32, rows ``first ..``) to ``(native, action)``; it is
    called group by group, in env order, once per step; its outputs are copied
    into float32 (N, act) arrays at once (the Beta samplers' dtype, which the
    envs' control cost keeps). ``obs_norm``/``rew_norm``
    are the :class:`SplitObsNorm`/:class:`SplitRewardNorm` over the same groups.
    """

    def __init__(self, envs, act, obs_norm, rew_norm):
        if not isinstance(envs, SplitVectorEnv):
            raise TypeError("PipelinedRollout steps a SplitVectorEnv")
        if obs_norm.bounds != envs.bounds or (rew_norm is not None and rew_norm.bounds != envs.bounds):
            raise ValueError("normalizers must be split exactly like the envs")
        self.envs, self.act = envs, act
        self.obs_norm, self.rew_norm = obs_norm, rew_norm
        self.observations = None
        self._prefetched = False  # group 0's physics for the next step is running
        self._next = None         # (native, actions) already drawn for the next step

    @property
    def pending(self):
        """True while actions of the current policy are already in flight for the next step."""
        return self._prefetched

    def start(self, observations):
        """Begin stepping from ``observations`` (e.g. ``run_phase_warmup(...).next_obs``)."""
        if self._prefetched:
            raise RuntimeError("a prefetched step is in flight; finish with step(prefetch=False)")
        self.observations = np.ascontiguousarray(observations, dtype=np.float32)
        self._next = None

    def _draw(self, native, actions, observations, group):
        begin, end = self.envs.bounds[group]
        part_native, part_actions = self.act(np.ascontiguousarray(observations[begin:end]), begin)
        native[begin:end] = part_native
        actions[begin:end] = part_actions

    def _empty_actions(self):
        n, shape = self.envs.num_envs, self.envs.single_action_space.shape
        return np.empty((n,) + shape, dtype=np.float32), np.empty((n,) + shape, dtype=np.float32)

    def step(self, prefetch=True):
        if self.observations is None:
            raise RuntimeError("start(observations) before step()")
        envs, groups, bounds = self.envs, self.envs.groups, self.envs.bounds
        runner, count = envs.runner, len(groups)
        observations = self.observations
        if self._next is None:
            native, actions = self._empty_actions()
            self._draw(native, actions, observations, 0)
        else:
            native, actions = self._next
        if not self._prefetched:
            groups[0].step_submit(actions[bounds[0][0]:bounds[0][1]], runner)
        if self._next is None:
            for g in range(1, count):
                self._draw(native, actions, observations, g)
        next_native, next_actions = self._empty_actions() if prefetch else (None, None)
        next_obs = np.empty_like(observations)
        results, rewards, transition_obs = [], [None] * count, [None] * count
        for g, (group, (begin, end)) in enumerate(zip(groups, bounds)):
            result = group.step_collect()
            if g + 1 < count:
                groups[g + 1].step_submit(actions[bounds[g + 1][0]:bounds[g + 1][1]], runner)
            elif prefetch and count > 1:  # group 0's t + 1 actions were drawn at g = 0
                groups[0].step_submit(next_actions[bounds[0][0]:bounds[0][1]], runner)
            raw_obs, raw_reward, terms, truncs, infos = result
            rewards[g] = (self.rew_norm.groups[g].normalize(raw_reward, terms)
                          if self.rew_norm is not None else raw_reward)
            next_obs[begin:end], transition_obs[g] = self.obs_norm.groups[g].normalize_step(
                raw_obs, terms, truncs, infos)
            results.append(result)
            if prefetch:
                # Group g's actions for t + 1, drawn after every group's draw for t.
                self._draw(next_native, next_actions, next_obs, g)
                if count == 1:
                    groups[0].step_submit(next_actions, runner)
        self._prefetched = prefetch
        self._next = (next_native, next_actions) if prefetch else None
        self.observations = next_obs
        _, raw_rewards, terms, truncs, infos = _join(groups, results)
        return Transition(observations, native, actions, raw_rewards, np.concatenate(rewards), terms, truncs,
                          next_obs, np.concatenate(transition_obs), infos)

    def close(self):
        """Collect any prefetched step (discarding it) so the envs can be closed safely."""
        if self._prefetched:
            self.envs.groups[0].step_collect()
            self._prefetched = False
