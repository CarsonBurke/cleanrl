"""One-off generator: derives meta_target_control_v3 (control_v1 + anchor policy + advantage recompute)."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target control v1: v9 without meta-learning.", """# Meta-target control v3: control v1 (fixed rule y = c A, Gauss-Newton student) with two options.
# --anchor-period N: the regression target is relative to an anchor policy, log pi(a) - log pi_anchor(a) = c A, as
# V-MPO's target network: --anchor-mode reset holds the anchor for N rollouts, then resets it to the current policy;
# lag keeps it N rollouts behind. Within the window rollouts do not stack their steps: each pulls the policy to
# anchor + c A_k, so the total drift (and sharpening) across the window is bounded. N = 1 is control v1.
# --recompute-advantages: after the critic update, recompute values, truncation bootstraps and GAE with the updated
# critic before the actor uses them.
#
# control v1 header follows.
# Meta-target control v1: v9 without meta-learning.""")
rep('''    rule_target_kl: float = 0.002
    """kl: per-update KL(pi_old || pi_new) that c adapts toward"""
''', '''    rule_target_kl: float = 0.002
    """kl: per-update KL(pi_old || pi_new) that c adapts toward"""
    anchor_period: int = 1
    """rollouts per anchor window (1: the target is relative to the current policy, as control v1)"""
    anchor_mode: Literal["reset", "lag"] = "reset"
    """reset: anchor held for anchor_period rollouts, then reset; lag: anchor is the policy anchor_period rollouts ago"""
    recompute_advantages: bool = False
    """recompute GAE with the updated critic before the actor update"""
''')
rep('''    if not args.cuda:''', '''    if args.anchor_period < 1:
        raise ValueError("anchor_period must be at least 1")
    if not args.cuda:''')
rep("import os\n", "import collections\nimport os\n")
rep("        params = {name: p.detach().clone() for name, p in actor.named_parameters()}\n",
    '''        params = {name: p.detach().clone() for name, p in actor.named_parameters()}
        # Policies before the most recent updates, newest last (lag) / the current window's anchor (reset).
        history = collections.deque(maxlen=args.anchor_period)
        anchor = params
''')
rep('''                named["critic/value_loss"] = value_loss.detach()
''', '''                named["critic/value_loss"] = value_loss.detach()
            if args.recompute_advantages:
                with timer.span("gae"), torch.no_grad():
                    values = critic(obs.flatten(0, 1)).view(T, E)
                    tail_value = critic(transfer.observation(next_obs_np)).flatten()
                    truncation_values = bootstraps.resolve(critic, device)
                    raw_adv, returns = gae_fn(batch.rewards, values, batch.terminations, batch.truncations,
                                              truncation_values, tail_value, args.gamma, args.gae_lambda)
                    adv = (raw_adv - raw_adv.mean()) / (raw_adv.std() + 1e-8)
''')
rep('''                    old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                    credit = coef * adv[..., None].expand_as(dim_logp)''', '''                    current = {name: value.clone() for name, value in params.items()}
                    if args.anchor_mode == "lag":
                        history.append(current)
                        anchor = history[0]
                    elif (iteration - 1) % args.anchor_period == 0:
                        anchor = current
                    alpha_anchor, beta_anchor = beta_parameters(functional_call(actor, anchor, (obs,)))
                    anchor_native = Beta(alpha_anchor, beta_anchor, validate_args=False).log_prob(native)
                    credit = coef * adv[..., None].expand_as(dim_logp)''')
rep('''                    params, cg_residual = realize(actor, params, obs, native, old_native, credit,''',
    '''                    params, cg_residual = realize(actor, params, obs, native, anchor_native, credit,''')
rep('''                    realized = Beta(alpha_new, beta_new, validate_args=False).log_prob(native) - old_native''',
    '''                    realized = Beta(alpha_new, beta_new, validate_args=False).log_prob(native) - anchor_native''')
rep('''                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
''', '''                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
                        "update/kl_anchor_new": beta_kl(alpha_anchor, beta_anchor, alpha_new, beta_new).sum(-1).mean(),
''')
open(dst, "w").write(s)
