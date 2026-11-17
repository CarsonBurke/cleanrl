# Retro-Write

Attention routes information from earlier states to later ones. This family adds the
reverse channel: later states route *targets* back to earlier commitments, and each
delivery is a weight write. What gets committed, when it resolves and how hard to
update are learned by the PPO loss. Forked from the sepclip true control
(`awr/ppo_continuous_action_ppo_sepclip_control_v1.py` with
`--learning-rate 0.0024 --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2`, about
8923 last-20 on HalfCheetah-v4, seed 1, 8M steps); those flags are the defaults here.

## Mechanism

A plastic site sits beside a layer of the actor. It owns a slow matrix P, part of
theta, and one fast matrix W per environment. At step t, with the layer's unit-norm
input c_t (v2; v1's differences are under Versions):

1. **Resolve.** The query q_t = query(c_t) attends over the commits of the last
   `window` steps of this episode, plus a null slot, with a learned bias per delay.
   It reads them through that attention: their pooled context v_t, the action taken
   there, and the reward collected since. The outcome is o_t = outcome([c_t, read]).
2. **Write.** `W += m_t (o_t - (P + W) v^_t) v^_t^T`, with v^_t = v_t / |v_t| and
   m_t = sum_s a_{t,s} eta_s <= 1. No backward pass.
3. **Use.** `p_t = (P + W) c_t` is added to the layer's output, so the prediction
   conditions the action.
4. **Commit.** The step emits a key and a rate eta_t from c_t; the action joins the
   commit once it is sampled.

| Fixed by design | Learned |
|---|---|
| An earlier commitment regresses to a later outcome | The outcome, which is the target |
| The write is rank-one at the committing context | Which later step resolves it, and at what delay |
| | How much to update |

Two losses, kept apart. The inner loss (prediction against o) moves only W. The PPO
loss moves only theta, heads included, and its gradient crosses every write of the
rollout.

**Exact parallel replay.** The heads read only the site's input, never its own
predictions. So the prediction y_r read at resolution solves a unit lower-triangular
linear system,

    y_r + sum_{j<r} m_j (v^_j . v^_r) y_j = (P + W_0) v^_r + sum_{j<r} m_j (v^_j . v^_r) o_j

and `p_t = (P + W_0) c_t + sum_{j<=t} m_j (v^_j . c_t) (o_j - y_j)`. One triangular
solve per site recomputes all 1024 steps of all envs under new theta, with gradients.
The host runs the recursion step by step during the rollout and owns W;
`plastic/host_policy_error` and `plastic/<site>/host_write_error` compare the two
every rollout.

**Start.** The outcome heads are zero-initialized, so nothing is written and update 0
is the control. Routing (keys, queries, rates) gets no gradient until outcomes are
nonzero.

**Mapping from the original design.** A lifetime is one env's stream
(`--fast-life lifetime`: W persists across episodes and rollouts; `rollout`: W restarts
every rollout, so the PPO gradient sees every write that acts). The starved context
is the pending window (32 steps against 500k). The truncation window of the outer
gradient is one rollout: the starting W is a constant, and pending commits are
dropped at the rollout boundary. Folding (`--fold-interval`) adds the env-mean W to P
and resets W. `--no-plastic-write` keeps P alone, the control for its extra linear
path.

## Diagnostics

- `plastic/gain_total`, `plastic/gain_recent`: first-order return lost by removing W, or
  by freezing it at the rollout's start. Their difference is what W carried in from
  earlier rollouts, the retention the outer gradient never saw (kill test 2).
- `plastic/kl_*`: how far those two counterfactual policies are from the one that acted.
- `plastic/<site>/error_rms` against `outcome_rms`: whether predictions meet outcomes.
- `plastic/<site>/delay`, `routed_mass`, `rate`: the learned resolution delay, the share
  of attention not on the null slot, and eta.

## Versions

| Version | Change | Result |
|---|---|---|
| v1 | first system: the write is `sum_s a_ts eta_s (o_t - p_s) c_s^T` against the prediction stored at commit, and the outcome reads `[c_t, a_{t-1}, r_{t-1}]`; sites `head` and `second` | `head` 7903, `second,head` 7616, `none` 6301: all inside the control's own spread (below). `second` stays at its initial routing and writes little; `gain_recent` is zero within noise |
| v2 | write at the pooled commit context against the current prediction (normalized LMS, gain <= 1); resolver reads the commit's action and reward since; `--fast-life`, `--no-plastic-write` | lifetime 6622, `--fast-life rollout` 7714, `--no-plastic-write` 8166: no gain over the control. Routing still does not move (delay 16-17 of 32); `gain_recent` reaches 0.003-0.006 only with `rollout` |

## Noise floor

`--plastic-sites none` is the control's algorithm with the batch laid out env-major, so
it differs from the control script only in float summation order. Last-20 returns,
HalfCheetah-v4, 8M steps:

| Seed | control script | v1 `none` |
|---|---|---|
| 1 | 8923 (jobs 16257 and 19464, bit-identical) | 6301 (two runs, bit-identical) |
| 2 | 8481 | 8255 |
| 3 | 8028 | 8519 |

A rounding-level change moved seed 1 by 2600, so one seed cannot rank variants that
land between 6300 and 8900.
