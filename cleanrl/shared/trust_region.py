"""Shared per-write policy-KL trust region (PROTOCOL "TRUST-REGION SOLVE BUG"), robust to fp noise.

The solve is lead-explore's `solve_trust_scale` from mw_explore v7/v8, moved here with IDENTICAL semantics (so
its runs count as runs of this module); every tree should import it instead of copying a cap.

Why: v13's cap, sqrt(budget / full KL) then one sqrt correction from where that lands, divides by noise when a
proposal is 1e4-1e9x over budget: the first rescale lands below the ~1e-7 nat fp32 floor of the closed-form Beta
KL, the correction blows up and the write lands far over budget (measured: one write at 1.06e5 x 0.01).

`solve_trust_scale(kl_at, full_kl, budget, bad)` -> (scale, fired, written_kl), all (A,), per agent:
  1. capped agents (full KL > budget, not `bad`): first = sqrt(budget / full KL), differentiable;
  2. one corrective sqrt rescale from where `first` lands, its factor clamped to <= 4x; a negative, nonfinite or
     below-floor (budget x 1e-6) landed KL is a failure: no correction, never a jump toward scale 1;
  3. `bad` agents (nonfinite proposal, or nonfinite full KL) get scale 0: they write nothing;
  4. if the written KL is outside [budget / 2, 2 budget] (`fired`, the safeguard), the scale is re-found by
     bisection on log scale over [1e-12, 1] (a nonfinite KL counts as over), then one differentiable sqrt
     rescale with factor in [1/2, 2], kept only if it lands in the band (else the bisection's scale).
Uncapped agents keep scale 1. Gradients flow through steps 1-2 (and the refinement when it is kept), as in v13.
`kl_at(scale (A,))` must return the (A,) KL of the write at that scale, deterministically; compute it in float64
(`beta_kl`): the fp32 closed form averaged over 16k states carries ~2e-7 of noise, fp64 is clean to s = 1e-7.
Log `fired` (how often the safeguard runs) and the isolated agents.

Known limit of v1 (kept for identical semantics; `solve_trust_scale_v2` removes it): the bisection floor is scale 1e-12, so a capped agent whose budget
scale is below 1e-12 and that also misses the band in steps 1-2 is written at 1e-12. The tests pin the regime
where the band is guaranteed.

Second solve, `solve_normalized_trust(kl_at, budget, ones)`: mw_min v1's `solve_trust`, also with IDENTICAL
semantics, for a proposal first normalized to a fixed per-element RMS (`normalize_proposal`, PROBE_RMS 1e-3), so
the scale-1 probe sits in the near-quadratic range whatever the raw size (PROTOCOL fix 1). Two differentiable sqrt
rescales from scale 1 (scale <= MAX_SCALE 30; a nonfinite KL reads as 1e30 and shrinks the scale); safeguard: an
agent whose written KL is nonfinite or outside [0.5, 2] x budget (unless at MAX_SCALE under budget) is bisected on
log scale over [1e-8, 30] to the largest scale under budget, detached (0 if even 1e-8 is over). Hard bound 2x
budget. Prefer it for new versions (the reference candidate mw_min v1 uses it); the two solves are different
algorithms, so a version must name which one it runs.

Companions: `beta_kl` (float64 closed form); `nonfinite_rows` / `isolate_rows` to quarantine a nonfinite agent
(freeze, zero or reset its rows, and log it) instead of failing the population.
"""
import math

import torch

KL_FLOOR_FRACTION = 1e-6
"""a landed KL below budget * 1e-6 is a measurement failure, not a size (fp32 Beta KL floor ~1e-7)"""
CORRECTION_MAX = 4.0
BISECT_STEPS = 40
BISECT_MIN_SCALE = 1e-12


def beta_kl(alpha_p, beta_p, alpha_q, beta_q):
    """Elementwise KL(Beta(alpha_p, beta_p) || Beta(alpha_q, beta_q)) in float64 (differentiable).

    The fp32 closed form cancels O(10) lgamma terms (~1e-7 nats of noise); float64 resolves far smaller KLs.
    """
    ap, bp, aq, bq = (x.double() for x in (alpha_p, beta_p, alpha_q, beta_q))
    sp, sq = ap + bp, aq + bq
    return (torch.lgamma(aq) + torch.lgamma(bq) - torch.lgamma(sq)
            - torch.lgamma(ap) - torch.lgamma(bp) + torch.lgamma(sp)
            + (ap - aq) * torch.digamma(ap) + (bp - bq) * torch.digamma(bp)
            + (sq - sp) * torch.digamma(sp))


def bisect_scale(kl_at, budget, fire, floor):
    """(A,) per-agent scale with KL in [budget / 2, budget], by bisection on log scale over [1e-12, 1] for the
    `fire` agents (others return 1); a nonfinite KL counts as over budget. If no scale lands in the band, the largest
    one known not to exceed the budget. (`floor` is unused; kept for the v7/v8 signature.)"""
    lo = torch.full(fire.shape, math.log(BISECT_MIN_SCALE), dtype=torch.float64, device=fire.device)
    hi = torch.zeros_like(lo)
    found = ~fire
    result = torch.ones_like(lo)
    for _ in range(BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        kl = kl_at(mid.exp())
        over = ~kl.isfinite() | (kl > budget)
        inside = ~over & (kl >= 0.5 * budget) & ~found
        result = torch.where(inside, mid.exp(), result)
        found = found | inside
        hi, lo = torch.where(over, mid, hi), torch.where(over, lo, mid)
        if bool(found.all()):
            break
    return torch.where(found, result, lo.exp())


def solve_trust_scale(kl_at, full_kl, budget, bad):
    """Per-agent write scale for a policy-KL budget (see the module doc). Returns (scale (A,) float64, fired (A,)
    bool: the bisection safeguard ran, written KL (A,) detached)."""
    floor = budget * KL_FLOOR_FRACTION
    full_kl = full_kl.double()
    capped = (full_kl > budget) & ~bad
    first = (budget / torch.where(capped, full_kl, budget)).clamp(max=1.0).sqrt()
    landed = kl_at(first).double()
    sound = landed.isfinite() & (landed > floor)
    factor = (budget / torch.where(sound, landed, budget)).sqrt().clamp(max=CORRECTION_MAX)
    scale = torch.where(capped & sound, first * factor, first).clamp(max=1.0)
    scale = torch.where(bad, torch.zeros_like(scale), scale)
    with torch.no_grad():
        written_kl = kl_at(scale).double()
        fired = capped & ~((written_kl >= 0.5 * budget) & (written_kl <= 2.0 * budget))
    if bool(fired.any()):
        with torch.no_grad():
            anchor = bisect_scale(kl_at, budget, fired, floor)
        at = kl_at(anchor).double()
        ok = at.isfinite() & (at > floor)
        refined = (anchor * (budget / torch.where(ok, at, budget)).sqrt().clamp(0.5, 2.0)).clamp(max=1.0)
        with torch.no_grad():
            again = kl_at(refined).double()
            good = again.isfinite() & (again >= 0.5 * budget) & (again <= 2.0 * budget)
            fallback = kl_at(anchor).double()
        scale = torch.where(fired, torch.where(good, refined, anchor), scale)
        written_kl = torch.where(fired, torch.where(good, again, fallback), written_kl)
    return scale, fired, written_kl


def bisect_scale_v2(kl_at, budget, fire):
    """bisect_scale without the 1e-12 floor: the lower end halves (in log, a decade per step) until its KL is under
    budget or the scale is below 1e-30, then the bisection runs on [lo, 1]. Same band and fallback as v1."""
    lo = torch.full(fire.shape, math.log(BISECT_MIN_SCALE), dtype=torch.float64, device=fire.device)
    for _ in range(18):  # 1e-12 -> 1e-30
        kl = kl_at(lo.exp())
        over = fire & (~kl.isfinite() | (kl > budget))
        if not bool(over.any()):
            break
        lo = torch.where(over, lo - math.log(10.0), lo)
    hi = torch.zeros_like(lo)
    found = ~fire
    result = torch.ones_like(lo)
    for _ in range(BISECT_STEPS + 20):  # the bracket can be 30 decades wide
        mid = 0.5 * (lo + hi)
        kl = kl_at(mid.exp())
        over = ~kl.isfinite() | (kl > budget)
        inside = ~over & (kl >= 0.5 * budget) & ~found
        result = torch.where(inside, mid.exp(), result)
        found = found | inside
        hi, lo = torch.where(over, mid, hi), torch.where(over, lo, mid)
        if bool(found.all()):
            break
    return torch.where(found, result, lo.exp())


def solve_trust_scale_v2(kl_at, full_kl, budget, bad):
    """solve_trust_scale with bisect_scale_v2: the 2x-budget guarantee holds for any proposal whose budget scale is
    above 1e-30 (v1 writes at 1e-12 below that floor). Identical to v1 whenever v1's safeguard does not fire or
    its bisection finds the band above 1e-12 -- except that v2 probes the floor first."""
    floor = budget * KL_FLOOR_FRACTION
    full_kl = full_kl.double()
    capped = (full_kl > budget) & ~bad
    first = (budget / torch.where(capped, full_kl, budget)).clamp(max=1.0).sqrt()
    landed = kl_at(first).double()
    sound = landed.isfinite() & (landed > floor)
    factor = (budget / torch.where(sound, landed, budget)).sqrt().clamp(max=CORRECTION_MAX)
    scale = torch.where(capped & sound, first * factor, first).clamp(max=1.0)
    scale = torch.where(bad, torch.zeros_like(scale), scale)
    with torch.no_grad():
        written_kl = kl_at(scale).double()
        fired = capped & ~((written_kl >= 0.5 * budget) & (written_kl <= 2.0 * budget))
    if bool(fired.any()):
        with torch.no_grad():
            anchor = bisect_scale_v2(kl_at, budget, fired)
        at = kl_at(anchor).double()
        ok = at.isfinite() & (at > floor)
        refined = (anchor * (budget / torch.where(ok, at, budget)).sqrt().clamp(0.5, 2.0)).clamp(max=1.0)
        with torch.no_grad():
            again = kl_at(refined).double()
            good = again.isfinite() & (again >= 0.5 * budget) & (again <= 2.0 * budget)
            fallback = kl_at(anchor).double()
        scale = torch.where(fired, torch.where(good, refined, anchor), scale)
        written_kl = torch.where(fired, torch.where(good, again, fallback), written_kl)
    return scale, fired, written_kl


def nonfinite_rows(tensors, rows):
    """(rows,) bool: some element of the row (agent; leading dim) of some tensor is nonfinite."""
    ok = torch.ones(rows, dtype=torch.bool, device=tensors[0].device)
    for t in tensors:
        ok = ok & t.detach().reshape(rows, -1).isfinite().all(1)
    return ~ok


def isolate_rows(values, bad, fallback):
    """The dict `values` with each `bad` row replaced by `fallback`'s row (same keys and shapes: the old state to
    freeze the agent, zeros for a no-op step, or a fresh state to reset it). Sync-free; log `bad.sum()` and keep
    the population running."""
    return {name: torch.where(bad.view(-1, *(1,) * (value.dim() - 1)), fallback[name], value)
            for name, value in values.items()}


PROBE_RMS = 1e-3
"""Per-element rms of the normalized proposal at scale 1 (mw_min v1: a wide row moves ~8e-3 rad, near 0.01 nats)."""
MAX_SCALE = 30.0
"""Largest normalized scale: a per-element rms of 0.03, for directions the policy barely feels."""


def normalize_proposal(flat, probe_rms=PROBE_RMS):
    """(A, W) flat proposal -> (the proposal at per-element rms `probe_rms`, its raw rms (A,)). Smooth at zero: an
    untrained (zero) proposal still passes a finite gradient to the heads (mw_min v1)."""
    size = (flat.square().mean(1) + 1e-24).sqrt()
    return flat * (probe_rms / size)[:, None], size


def solve_normalized_trust(kl_at, budget, ones, low=0.5, high=2.0, iterations=40):
    """(A,) scale with kl_at(scale) ~ budget, from scale `ones`: two differentiable square-root rescales (KL is near
    quadratic in the scale of a fixed-size proposal), so the meta-gradient sees the bounded map. Safeguard: an agent
    whose written KL is nonfinite or outside [low, high] x budget (unless at MAX_SCALE below budget) is bisected on
    log scale to the largest scale under budget, detached (no write at all if even 1e-8 is over); the meta-gradient
    then treats that scale as a constant. The hard bound is therefore 2 x budget; the rescales normally land within a
    few percent. Returns the scale and metrics. (mw_min v1's solve_trust, verbatim.)"""
    scale = ones
    for _ in range(2):
        kl = kl_at(scale)
        kl = torch.where(kl.isfinite(), kl, torch.full_like(kl, 1e30))  # a nonfinite KL shrinks, never NaNs, the scale
        scale = (scale * (budget / kl.clamp_min(1e-30)).sqrt()).clamp(max=MAX_SCALE)
    with torch.no_grad():
        written = kl_at(scale)
        ratio = written / budget
        fired = ~(ratio.isfinite() & (ratio <= high) & ((ratio >= low) | (scale >= MAX_SCALE)))
        safe = scale
        if fired.any().item():
            lo = torch.full_like(scale, math.log(1e-8))
            hi = torch.full_like(scale, math.log(MAX_SCALE))
            for _ in range(iterations):
                mid = 0.5 * (lo + hi)
                over = ~(kl_at(mid.exp()) <= budget)  # nonfinite counts as over
                hi, lo = torch.where(over, mid, hi), torch.where(over, lo, mid)
            safe = torch.where(kl_at(lo.exp()) <= budget, lo.exp(), torch.zeros_like(lo))
            written = torch.where(fired, kl_at(safe), written)
    scale = torch.where(fired, safe, scale)
    return scale, {"written_kl": written, "trust_scale": scale.detach(), "safeguard": fired.double()}
