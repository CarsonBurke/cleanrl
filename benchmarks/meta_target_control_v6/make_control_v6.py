"""One-off generator: derives meta_target_control_v6 (V-MPO-style critic) from control_v5."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target control v5: control v1 with V-MPO-style online value targets.", """# Meta-target control v6: control v5's critic made V-MPO-like. V-MPO uses each sample once, takes one gradient step
# per batch with the targets bootstrapped from the current value network, and has no value clip. v6 splits the
# rollout into --critic-minibatches shuffled minibatches for --critic-epochs passes (default 16 x 1: every sample is
# used once, 16 steps against v1's 10 full-batch steps), recomputes the returns from the current critic before every
# step, and drops the clip around V_old. lambda 0.95 stays: its ~20-step horizon is close to V-MPO's n-step returns
# over short unrolls. The actor is control v1's.
#
# control v5 header follows.
# Meta-target control v5: control v1 with V-MPO-style online value targets.""")
rep('''    critic_epochs: int = 10
''', '''    critic_epochs: int = 1
    critic_minibatches: int = 16
    """critic steps per pass, each on a disjoint shuffled slice of the rollout"""
''')
rep('''    value_clip: float = 0.2''', '''    value_clip: float = float("inf")''')
rep('''    """recompute the critic's GAE returns from the current critic before each critic epoch (False: control v1)"""''',
    '''    """recompute the critic's GAE returns from the current critic before each critic step"""''')
rep('''    if min(args.num_envs, args.num_steps, args.student_cg_iterations, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout, iteration and epoch counts must be positive")''',
    '''    if min(args.num_envs, args.num_steps, args.student_cg_iterations, args.critic_epochs,
           args.critic_minibatches) <= 0:
        raise ValueError("environment, rollout, iteration, epoch and minibatch counts must be positive")
    if (args.num_envs * args.num_steps) % args.critic_minibatches:
        raise ValueError("critic_minibatches must divide the rollout")''')
rep('''                for epoch in range(args.critic_epochs):
                    if args.online_value_targets and epoch > 0:  # bootstrap from the current critic, stop-gradient''',
    '''                order = torch.cat([torch.randperm(T * E, device=device) for _ in range(args.critic_epochs)])
                for index, minibatch in enumerate(order.view(-1, T * E // args.critic_minibatches)):
                    if args.online_value_targets and index > 0:  # bootstrap from the current critic, stop-gradient''')
rep('''                    value_loss = value_loss_fn(critic, flat_obs, flat_returns, flat_values, args.value_clip)''',
    '''                    value_loss = value_loss_fn(critic, flat_obs[minibatch], flat_returns[minibatch],
                                               flat_values[minibatch], args.value_clip)''')
open(dst, "w").write(s)
