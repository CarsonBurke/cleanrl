"""One-off generator: derives meta_target_control_v5 (control_v1 + V-MPO-style online value targets) from control_v1."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target control v1: v9 without meta-learning.", """# Meta-target control v5: control v1 with V-MPO-style online value targets. PPO (and v1) computes the critic's
# GAE returns once per rollout from V_old and fits those fixed targets for every critic epoch, so late epochs fit
# bootstraps from a network several steps stale. V-MPO bootstraps each step's target from the current value network
# (stop-gradient). v5 recomputes the returns from the current critic before every critic epoch; lambda, the value
# clip around V_old and the actor's advantages (from V_old, as in v1) are unchanged, so only target staleness moves.
#
# control v1 header follows.
# Meta-target control v1: v9 without meta-learning.""")
rep('''    critic_epochs: int = 10
''', '''    critic_epochs: int = 10
    online_value_targets: bool = True
    """recompute the critic's GAE returns from the current critic before each critic epoch (False: control v1)"""
''')
rep('''                flat_obs, flat_returns, flat_values = obs.flatten(0, 1), returns.flatten(), values.flatten()
                for _ in range(args.critic_epochs):
                    value_loss = value_loss_fn(critic, flat_obs, flat_returns, flat_values, args.value_clip)''', '''                flat_obs, flat_returns, flat_values = obs.flatten(0, 1), returns.flatten().clone(), values.flatten()
                fixed_returns = flat_returns
                for epoch in range(args.critic_epochs):
                    if args.online_value_targets and epoch > 0:  # bootstrap from the current critic, stop-gradient
                        with torch.no_grad():
                            current = value_model(flat_obs).view(T, E)
                            current_tail = value_model(transfer.observation(next_obs_np)).flatten()
                            _, online_returns = gae_fn(batch.rewards, current, batch.terminations, batch.truncations,
                                                       bootstraps.resolve(value_model, device), current_tail,
                                                       args.gamma, args.gae_lambda)
                            flat_returns = online_returns.flatten().clone()  # gae_fn may reuse its output buffers
                    value_loss = value_loss_fn(critic, flat_obs, flat_returns, flat_values, args.value_clip)''')
rep('''                named["critic/value_loss"] = value_loss.detach()''', '''                named["critic/value_loss"] = value_loss.detach()
                named["critic/target_drift"] = (flat_returns - fixed_returns).square().mean().sqrt()''')
open(dst, "w").write(s)
