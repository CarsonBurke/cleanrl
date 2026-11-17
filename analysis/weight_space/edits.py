"""Edit recipes for the SepClip control actor.

Every recipe maps a model state dict to a new one of identical keys, shapes and
dtypes, so the architecture, the host mirror and inference cost are unchanged.

Head geometry. The actor head computes, per output k,
    z_k = g_k * (w_k . f + b_k),   |w_k| = 1,   |f| = 8,
and alpha_j = softplus(z_j) + 1, beta_j = softplus(z_{j+6}) + 1 for joint j.
``fold_head`` absorbs g into an affine map A = g * [W | b] (12 x 65), where
editing is linear. ``unfold_head`` writes A back with unit rows and the norm in
``readout_gain``, i.e. back onto the trainer's nGPT manifold, so an edited
checkpoint could even resume training without a hidden renormalization jump.
Per joint, d_j = z_alpha - z_beta sets where the Beta sits (its mean) and
s_j = z_alpha + z_beta sets how concentrated it is.
"""
import torch

ACT = 6


def fold_head(model, trunk="actor"):
    g = model[f"{trunk}.readout_gain"].double()
    W = model[f"{trunk}.head.0.weight"].double()
    b = model[f"{trunk}.head.0.bias"].double()
    return torch.cat((g[:, None] * W, (g * b)[:, None]), dim=1)


def unfold_head(model, A, trunk="actor"):
    """Write back only rows that differ from the current fold, so untouched outputs
    stay bit-identical instead of picking up fold/unfold rounding."""
    current = fold_head(model, trunk)
    rows = (A[:, :-1] != current[:, :-1]).any(dim=1)
    gain, weight, bias = (model[f"{trunk}.{name}"] for name in
                          ("readout_gain", "head.0.weight", "head.0.bias"))
    norms = A[rows, :-1].norm(dim=1)
    gain[rows] = norms.to(gain.dtype)
    weight[rows] = (A[rows, :-1] / norms[:, None]).to(weight.dtype)
    biased = rows | (A[:, -1] != current[:, -1])
    bias[biased] = (A[biased, -1] / gain[biased].double()).to(bias.dtype)


def to_mean_concentration(A):
    """Rows 0..5 become d_j (mean logit), rows 6..11 become s_j (concentration logit)."""
    return torch.cat((A[:ACT] - A[ACT:], A[:ACT] + A[ACT:]))


def from_mean_concentration(M):
    d, s = M[:ACT], M[ACT:]
    return torch.cat(((s + d) / 2, (s - d) / 2))


def edit_head(model, fn):
    """Apply ``fn`` to the (d, s) affine map in place."""
    A = fold_head(model)
    M = to_mean_concentration(A)
    # Apply as a delta: the map is linear, so untouched entries get exactly zero.
    unfold_head(model, A + from_mean_concentration(fn(M.clone()) - M))


# --------------------------------------------------------------------------- recipes
# Each recipe is (mutate(model), prediction). Names are parsed by ``build``:
#   control                      the unedited checkpoint
#   zero:<stage>:<unit>          up row = 0, so that SiTU unit's product is 0
#   dgain:<x>[:<joint>]          mean logits d_j *= x (one joint or all)
#   sshift:<x>[:<joint>]         concentration logits s_j += x (tighter if x > 0)
#   ablate_dir:<path.pt>:<key>   project a saved 64-d unit direction out of the head input

def _zero_unit(stage, unit):
    def mutate(model):
        model[f"actor.{stage}.0.up.weight"][unit].zero_()
    return mutate, f"removes actor {stage} SiTU unit {unit}"


def _joints(spec):
    return slice(None) if spec is None else [int(j) for j in spec.split("+")]


def _dgain(x, joints=None):
    def fn(M):
        M[:ACT][_joints(joints)] *= x
        return M
    return (lambda model: edit_head(model, fn)), f"mean logits x{x}: actions move {'out' if x > 1 else 'in'}"


def _sshift(x, joints=None):
    def fn(M):
        M[ACT:, -1][_joints(joints)] += x
        return M
    return (lambda model: edit_head(model, fn)), f"concentration logit bias {x:+}: noise {'down' if x > 0 else 'up'}"


def _ablate_direction(path, key):
    u = torch.load(path, map_location="cpu")[key].double()
    u = u / u.norm()

    def fn_model(model):
        A = fold_head(model)
        A[:, :-1] -= (A[:, :-1] @ u)[:, None] * u[None, :]
        unfold_head(model, A)
    return fn_model, f"removes feature direction {key} from the head input"


def build(name, base):
    from analysis.weight_space.core import make_edit
    if name == "control":
        return make_edit(name, base, lambda model: None, "unedited checkpoint")
    kind, *rest = name.split(":")
    if kind == "zero":
        mutate, prediction = _zero_unit(rest[0], int(rest[1]))
    elif kind == "dgain":
        mutate, prediction = _dgain(float(rest[0]), rest[1] if len(rest) > 1 else None)
    elif kind == "sshift":
        mutate, prediction = _sshift(float(rest[0]), rest[1] if len(rest) > 1 else None)
    elif kind == "ablate_dir":
        mutate, prediction = _ablate_direction(rest[0], rest[1])
    elif kind in RECIPE_KINDS:
        mutate, prediction = RECIPE_KINDS[kind](float(rest[0]), *rest[1:])
    else:
        raise ValueError(f"unknown recipe {name!r}")
    return make_edit(name, base, mutate, prediction)


def _zscale(c, joints=None):
    """All logits of the chosen joints x c: one readout_gain scalar per output."""
    def mutate(model):
        gain = model["actor.readout_gain"]
        rows = torch.arange(2 * ACT) if joints is None else torch.tensor(
            [j + offset for j in map(int, joints.split("+")) for offset in (0, ACT)])
        gain[rows] *= c
    return mutate, f"inverse temperature x{c} on Beta logits: tighter, mode-ward actions"


def _sgain(c, joints=None):
    def fn(M):
        M[ACT:][_joints(joints)] *= c
        return M
    return (lambda model: edit_head(model, fn)), f"concentration logits x{c}"


def _random_head(scale, seed):
    """Neutral control: random perturbation of the folded head, Frobenius-matched."""
    def mutate(model):
        A = fold_head(model)
        noise = torch.randn(A.shape, generator=torch.Generator().manual_seed(int(seed)), dtype=A.dtype)
        unfold_head(model, A + noise * (float(scale) / noise.norm()))
    return mutate, f"random head perturbation |dA|_F={scale} (neutral control)"


RECIPE_KINDS = {"zscale": _zscale, "sgain": _sgain, "random_head": _random_head}


def _gain_jitter(log_mag, seed):
    """Neutral control for zscale: same 12 scalars, same |log| change, random signs."""
    def mutate(model):
        signs = torch.randint(0, 2, (2 * ACT,), generator=torch.Generator().manual_seed(int(seed))) * 2 - 1
        model["actor.readout_gain"] *= torch.exp(float(log_mag) * signs).to(model["actor.readout_gain"].dtype)
    return mutate, f"readout gains x exp(+-{log_mag}) random signs (neutral control)"


RECIPE_KINDS["gain_jitter"] = _gain_jitter


# --------------------------------------------------------------------------- mode-preserving concentration
# Spec: (alpha'-1, beta'-1) = c (alpha-1, beta-1) per state, which keeps the Beta mode
# fixed and multiplies the concentration excess by c. Exact only where softplus is
# linear; an affine logit map z' = r z + q per output (24 scalars: gain and bias)
# is fitted to the spec on visited states. No reward or environment signal enters.
# Fit/open-loop states: the trainer's own final rollout batch (16384 normalized obs at
# 8M steps), disjoint from every evaluation seed.
FIT_SNAPSHOT = ("runs/HalfCheetah-v4__sepclip_microscopy_v12_adam_control__1__1791260590/"
                "diagnostic_snapshot_7995008.pt")


def fit_states(device, snapshot=None):
    batch = torch.load(snapshot or FIT_SNAPSHOT, map_location="cpu", weights_only=False)["batch"]
    return batch["obs"].to(device)


def _actor_logits(model, obs):
    from analysis.weight_space.core import build_agent
    agent = build_agent(model).double()
    with torch.no_grad():
        return agent.actor(obs.double())


def fit_mode_preserving(model, c, obs, concentration_weight=0.01, iters=200):
    import torch.nn.functional as F
    z = _actor_logits(model, obs)
    A, B = F.softplus(z[:, :ACT]), F.softplus(z[:, ACT:])
    mode = A / (A + B)
    target_log_k = torch.log(c * (A + B))
    r = torch.full((2 * ACT,), float(c), dtype=z.dtype, device=z.device, requires_grad=True)
    q = torch.zeros(2 * ACT, dtype=z.dtype, device=z.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([r, q], max_iter=iters, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        s = F.softplus(r * z + q)
        A2, B2 = s[:, :ACT], s[:, ACT:]
        loss = ((A2 / (A2 + B2) - mode) ** 2).mean() + concentration_weight * (
            (torch.log(A2 + B2) - target_log_k) ** 2).mean()
        loss.backward()
        return loss
    optimizer.step(objective)
    return r.detach().cpu(), q.detach().cpu(), float(objective())


def _mode_preserving(c):
    from analysis.weight_space.core import DEVICE

    def mutate(model):
        r, q, loss = fit_mode_preserving(model, float(c), fit_states(DEVICE))
        gain, bias = model["actor.readout_gain"], model["actor.head.0.bias"]
        old_gain = gain.double().clone()
        gain.copy_((r * old_gain).to(gain.dtype))
        # z' = r g (w.f + b) + q = (r g)(w.f + b + q / (r g))
        bias.copy_((bias.double() + q / (r * old_gain)).to(bias.dtype))
        return {"r": r.tolist(), "q": q.tolist(), "loss": loss, "states": FIT_SNAPSHOT}
    return mutate, f"mode-preserving concentration x{c} (24 fitted gain/bias scalars)"


RECIPE_KINDS["mpc"] = _mode_preserving
