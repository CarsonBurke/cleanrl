"""One-off generator: derives meta_target_control_v4 (control_v1 + V-MPO-style anchor windows) from control_v1."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target control v1: v9 without meta-learning.", """# Meta-target control v4: control v1 with V-MPO's target-network structure. An anchor policy both acts and anchors:
# for --anchor-window rollouts the envs run the anchor (frozen), every rollout's (obs, action, anchor log-prob,
# advantage) joins a window buffer, and the online policy is the anchor plus one Gauss-Newton solve of
# log pi(a) - log pi_anchor(a) = c A over the whole buffer. At the window's end the anchor (and the behavior policy)
# becomes the online policy and the buffer clears. As in V-MPO the critic evaluates one fixed policy for the whole
# window, and each policy-improvement step is estimated from window x 16k samples rather than one noisy batch.
# --rule-step kl adapts c once per window toward a KL(anchor || online) target. control v3's anchor arms were not
# this: their data came from the current policy and each rollout's solve replaced the last, discarding progress.
#
# control v1 header follows.
# Meta-target control v1: v9 without meta-learning.""")
rep('''    rule_target_kl: float = 0.002
    """kl: per-update KL(pi_old || pi_new) that c adapts toward"""
''', '''    rule_target_kl: float = 0.002
    """kl: KL(pi_anchor || pi_online) per window that c adapts toward (adapted once per window)"""
    anchor_window: int = 1
    """rollouts the anchor acts for before it becomes the online policy (1: control v1)"""
''')
rep('''    if not args.cuda:''', '''    if args.anchor_window < 1:
        raise ValueError("anchor_window must be at least 1")
    if not args.cuda:''')
rep("        params = {name: p.detach().clone() for name, p in actor.named_parameters()}\n",
    '''        params = {name: p.detach().clone() for name, p in actor.named_parameters()}
        window = []  # (obs, native, anchor log-prob, credit) of the rollouts the current anchor generated
''')
rep('''                    old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                    credit = coef * adv[..., None].expand_as(dim_logp)
                    params, cg_residual = realize(actor, params, obs, native, old_native, credit,
                                                  args.student_cg_iterations, args.student_damping)
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))''', '''                    # The envs ran the anchor (the actor module), so these log-probs and advantages are the anchor's.
                    old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                    credit = coef * adv[..., None].expand_as(dim_logp)
                    window.append((obs.clone(), native.clone(), old_native, credit))  # upload() reuses its buffer
                    anchor = {name: p.detach() for name, p in actor.named_parameters()}
                    params, cg_residual = realize(actor, anchor, *(torch.cat(parts, 1) for parts in zip(*window)),
                                                  args.student_cg_iterations, args.student_damping)
                    alpha_new, beta_new = beta_parameters(functional_call(actor, params, (obs,)))''')
rep('''                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
''', '''                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
                        "update/window_samples": torch.tensor(float(len(window) * T * E), device=device),
''')
rep('''                    if args.rule_step == "kl":  # V-MPO-style step control, on device: no meta-learning
                        kl = named["update/kl_old_new"]
                        coef = torch.where(kl > 1.5 * args.rule_target_kl, coef / 1.5,
                                           torch.where(kl < args.rule_target_kl / 1.5, coef * 1.5, coef))''', '''                    if len(window) == args.anchor_window:  # the window closes: the online policy starts acting
                        for name, parameter in actor.named_parameters():
                            parameter.copy_(params[name])
                        window.clear()
                        if args.rule_step == "kl":  # V-MPO-style step control per window, no meta-learning
                            kl = named["update/kl_old_new"]
                            coef = torch.where(kl > 1.5 * args.rule_target_kl, coef / 1.5,
                                               torch.where(kl < args.rule_target_kl / 1.5, coef * 1.5, coef))''')
open(dst, "w").write(s)
