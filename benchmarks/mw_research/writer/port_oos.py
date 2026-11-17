"""Port lead-horizon's write diagnostics (in-sample gain ratio, out-of-sample gain, write cosine) into a writer
version: python port_oos.py <file>. Idempotent guard: refuses a file that already has them."""
import sys

path = sys.argv[1]
s = open(path).read()
assert "in_sample_gain_ratio" not in s, "already ported"
helpers = '''def weight_step(layout, previous, new):
    """(A, W) each agent's applied weight displacement in the flat writer's layout (chord of the sphere rows)."""
    return (layout.flatten({name: new[name] for name in GROUPS})
            - layout.flatten({name: previous[name] for name in GROUPS}))


def in_sample_gain_ratio(meta, previous, step, gradient, alpha, beta, noise, data, kl):
    """(A,) first-order in-sample gain gradient . step of each agent's write over the gain of a plain gradient write
    of the same policy KL (ported from mw_horizon_v1); also that gradient write's (A, W) step, to grade it out of
    sample on the next rollout."""
    norm = gradient.norm(dim=1).clamp_min(1e-30)
    direction = meta.layout.unflatten(gradient / norm[:, None])

    def probe_kl(eps):
        rows, _ = retract(previous, direction, eps)
        return meta.policy_kl(alpha, beta, previous, {**previous, **rows}, noise, data)

    eps = torch.full_like(norm, 1e-2)
    eps = eps * (kl / probe_kl(eps).clamp_min(1e-12)).sqrt()
    curvature = 2.0 * probe_kl(eps).clamp_min(1e-12) / eps.square()
    reach = (2.0 * kl / curvature).sqrt()
    return (gradient * step).sum(1) / (reach * norm), gradient * (reach / norm)[:, None]


def head_span_fraction('''
s = s.replace("def head_span_fraction(", helpers, 1)
old = "        history = deque(maxlen=args.unroll)\n"
assert s.count(old) == 1
s = s.replace(old, old + "        last_step, last_kept, graded = None, np.zeros(P, dtype=bool), None\n")
block = '''                    # lead-horizon's direction metrics: write cosine between consecutive writes, the in-sample gain
                    # ratio against a same-KL policy-gradient write, and both graded out of sample on the next
                    # rollout's policy gradient (write/oos_gain vs write/oos_gain_gradient_write).
                    step_now = weight_step(layout, previous, state)
                    consecutive = torch.as_tensor(keep & last_kept, device=device)
                    if consecutive.any():
                        named["write/write_cosine"] = F.cosine_similarity(step_now, last_step, dim=1)[consecutive].mean()
                    last_step, last_kept = step_now, keep.copy()
                    if (iteration - 1) % args.diagnostic_interval == 0 and keep.any():
                        gradient_now = policy_gradient(meta, weights, previous, data, P)
                        ratio, gradient_step = in_sample_gain_ratio(meta, previous, step_now, gradient_now, alpha,
                                                                    beta, rollout_noise, data,
                                                                    aux["written_kl"].clamp_min(1e-6))
                        named["write/in_sample_gain_ratio"] = ratio[applied].mean()
                        graded = (step_now, gradient_step, keep.copy())
                    elif graded is not None:
                        held = policy_gradient(meta, weights, previous, data, P)
                        unit = held / held.norm(dim=1, keepdim=True).clamp_min(1e-30)
                        both = torch.as_tensor(graded[2] & keep, device=device)
                        if both.any():
                            named["write/oos_gain"] = (unit * graded[0]).sum(1)[both].mean()
                            named["write/oos_gain_gradient_write"] = (unit * graded[1]).sum(1)[both].mean()
                        graded = None

'''
old = "                    for slot, fraction in schedule.milestones():\n"
assert s.count(old) == 1
s = s.replace(old, block + old)
open(path, "w").write(s)
print("ported", path)
