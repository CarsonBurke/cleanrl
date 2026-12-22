"""Figures + self-contained HTML explainer for the integrator toy (Toy 10).

Reads results/integrator_diagnose_a0.99.json (stage `diagnose` of integrator_commitment.py) and
results/integrator_retention_a0.99.json; writes figures/*.png and figures/integrator_explainer.html.
CPU only (plotting). Palette: the dataviz reference instance (light surface), categorical slots 1-3 validated all-pairs.
"""
import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
D = json.loads((HERE / "results/integrator_diagnose_a0.99.json").read_text())
RET = json.loads((HERE / "results/integrator_retention_a0.99.json").read_text())

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
S1C, S2C, S3C = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3 (blue, orange, aqua)
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
       "#184f95", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
GRAYS = LinearSegmentedColormap.from_list("neutral", ["#fcfcfb", "#c3c2b7"])  # recessive backdrop under colored marks
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.family": "DejaVu Sans",
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 2, "legend.frameon": False, "legend.labelcolor": INK2, "axes.unicode_minus": False})

fp = D["f"]
f = lambda x: fp["H1"] * np.exp(-(x - fp["C1"]) ** 2 / (2 * fp["S1"] ** 2)) + fp["H2"] * np.exp(-(x - fp["C2"]) ** 2 / (2 * fp["S2"] ** 2))
XV, T, A = D["x_valley"], D["T"], D["a"]
A_COL = {0.0: S1C, 0.9: S2C, 0.99: S3C}
ARMS = D["arms"]
ARM_COL = {"base": S1C, "hb0.9": S2C, "lr_x10": S3C}
ARM_LABEL = {"base": "baseline Adam", "hb0.9": "momentum 0.9", "lr_x10": "lr x10"}
SHOW = ["base", "hb0.9", "lr_x10"]
Lc = len(D["phase1"][0]["mu"])


def repel(ax, items, min_gap=0.06):
    """Direct labels at the right end of lines, pushed apart vertically in axes-fraction units. items: (y_data, text)."""
    ax.autoscale_view()
    lo, hi = ax.get_ylim()
    sc = (lambda v: np.log10(v)) if ax.get_yscale() == "log" else (lambda v: v)
    to_ax = lambda y: (sc(y) - sc(lo)) / (sc(hi) - sc(lo))
    ys = sorted(((to_ax(y), t) for y, t in items), key=lambda z: z[0])
    out = []
    for y, t in ys:
        if out and y - out[-1][0] < min_gap:
            y = out[-1][0] + min_gap
        out.append((y, t))
    for y, t in out:
        ax.text(1.01, y, t, transform=ax.transAxes, color=INK2, fontsize=8, va="center")


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 1: the task
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(wspace=0.28))
xs = np.linspace(-0.4, 1.0, 600)
ax1.plot(xs, f(xs), color=S1C)
ax1.axvline(XV, color=MUTED, lw=1)
ax1.annotate("near peak\nheight 1, start state x=0", (0.0, 1.0), (-0.38, 2.2), color=INK2, fontsize=9,
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax1.annotate("far peak\nheight 3", (fp["C2"], 3.0), (0.72, 2.6), color=INK2, fontsize=9,
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax1.text(XV + 0.015, 0.25, f"valley x={XV:.2f}", color=INK2, fontsize=9)
ax1.set(title="Reward per step r(x) (plus N(0,1) noise)", xlabel="plant state x", ylabel="r")
t = np.arange(0, 301)
for a in (0.0, 0.9, 0.99):
    x = 1 - a ** t
    ax2.plot(t, x, color=A_COL[a])
    pos = {0.0: (110, 1.03), 0.9: (45, 0.9), 0.99: (205, 0.76)}[a]
    ax2.text(*pos, f"a={a}  (time constant {1 / (1 - a):.0f} steps)" if a else "a=0  (x=u immediately)", color=INK2, fontsize=9)
ax2.axvline(T, color=MUTED, lw=1)
ax2.text(T + 4, 0.08, "episode ends\n(200 steps)", color=INK2, fontsize=9)
ax2.axhline(fp["C2"], color=GRID, lw=1)
ax2.text(4, fp["C2"] + 0.02, "far peak x=0.55", color=MUTED, fontsize=8)
ax2.set(title="Plant x' = a x + (1-a) u: response to holding u=1", xlabel="steps since u switched to 1", ylabel="x", ylim=(0, 1.1))
save(fig, "fig1_task.png")

# ---------------------------------------------------------------- figure 2: landscape
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.3))
Ld = D["landscape"]["0.99"]
mu, lc, J = np.array(Ld["mu"]), np.array(Ld["logc"]), np.array(Ld["J"])
ax = axs[0]
pc = ax.pcolormesh(mu, np.exp(lc), J.T, cmap=CMAP, shading="nearest", rasterized=True)
ax.set_yscale("log")
cb = fig.colorbar(pc, ax=ax, pad=0.02)
cb.set_label("expected J over one episode", color=INK2)
cb.outline.set_visible(False)
ax.grid(False)
ax.set(title="a=0.99: J of a constant-mean Beta policy", xlabel="mean action mu (held all episode)",
       ylabel="Beta concentration a+b (higher = less noise)")
imin = np.argmin(np.where((np.array(Ld["mu_det"]) > 0) & (np.array(Ld["mu_det"]) < 0.6), Ld["J_det"], 1e9))
mu_valley = Ld["mu_det"][imin]
for xm, yy, lab in ((0.0, 2400, "near basin"), (mu_valley, 400, "valley"), (0.78, 2400, "far basin")):
    ax.text(xm, yy, lab, color=INK if lab != "far basin" else SURFACE, fontsize=9, ha="center", va="top", fontweight="bold")
ax = axs[1]
for a in (0.0, 0.9, 0.99):
    L_ = D["landscape"][str(a)]
    ax.plot(L_["mu_det"], L_["J_det"], color=A_COL[a])
    md, Jd = np.array(L_["mu_det"]), np.array(L_["J_det"])
    i = np.argmax(Jd)
    off = {0.0: (0.06, 0, "left"), 0.9: (-0.06, -10, "right"), 0.99: (0.06, 10, "left")}[a]
    ax.text(md[i] + off[0], Jd[i] + off[1], f"a={a}", color=INK2, fontsize=9, ha=off[2])
ax.set(title="Noiseless J(mu) for a constant action", xlabel="mean action mu", ylabel="J", ylim=(0, 660))
ax.annotate("a=0.99: from mu=0, J first falls;\nthe far basin is not reached\nby local ascent along mu", (mu_valley, Ld["J_det"][imin]), (-0.95, 420),
            color=INK2, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
save(fig, "fig2_landscape.png")

# ---------------------------------------------------------------- figure 3: trajectories on the landscape
p1, p2 = D["phase1"], D["phase2"]
fork_ep = np.full(Lc, -1)
for rec in p1:
    for j, n in enumerate(rec["new"]):
        if n and fork_ep[j] < 0:
            fork_ep[j] = rec["ep"]
final_ret = {arm: np.array(p2[-1]["xT"][i * Lc:(i + 1) * Lc]) > XV for i, arm in enumerate(ARMS)}
cands = [j for j in range(Lc) if fork_ep[j] > 0]
kept = [j for j in cands if final_ret["lr_x10"][j]][:2]
lost = [j for j in cands if not final_ret["lr_x10"][j]][:1]
reps = list(dict.fromkeys(kept + lost + cands))[:3]
orc = D["oracle_ascent"]
fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True, gridspec_kw=dict(wspace=0.1))
for ax, arm in zip(axs, SHOW + ["oracle"]):
    ax.pcolormesh(mu, np.exp(lc), J.T, cmap=GRAYS, shading="nearest", rasterized=True)
    ax.set_yscale("log")
    ax.grid(False)
    for n_, j in enumerate(reps):
        pre = [(r["mu"][j], np.exp(r["logc"][j])) for r in p1 if r["ep"] <= fork_ep[j]]
        if arm == "oracle":
            post, col = [(r["mu"][j], np.exp(r["logc"][j])) for r in orc], INK
        else:
            i = ARMS.index(arm)
            post, col = [(r["mu"][i * Lc + j], np.exp(r["logc"][i * Lc + j])) for r in p2], ARM_COL[arm]
        pre, post = np.array(pre), np.array(post)
        ax.plot(pre[:, 0], pre[:, 1], color=MUTED, lw=1.2)
        ax.plot(post[:, 0], post[:, 1], color=col, lw=2)
        ax.scatter([post[0, 0]], [post[0, 1]], s=46, color=INK, edgecolor=SURFACE, linewidth=2, zorder=5)
        ax.scatter([post[-1, 0]], [post[-1, 1]], s=46, color=col, edgecolor=SURFACE, linewidth=2, zorder=5, marker="s" if arm == "oracle" else "o")
        ax.text(post[-1, 0] + 0.04, post[-1, 1] * 1.5 ** (n_ - 1), f"#{j}", color=INK, fontsize=8, va="center", clip_on=True)
    if arm == "oracle":
        ret = float((np.array(orc[-1]["xT"])[cands] > XV).mean())
        ttl = f"oracle: exact ascent, 300 steps  (far: {ret:.0%})"
    else:
        ret = final_ret[arm][cands].mean()
        ttl = f"{ARM_LABEL[arm]}  (kept far: {ret:.0%} of {len(cands)})"
    ax.set(title=ttl, xlabel="time-averaged mean action", xlim=(-0.95, 1.05),
           xticks=[-0.5, 0, 0.5, 1.0])
    ax.axvline(mu_valley, color=MUTED, lw=1)
axs[0].set_ylabel("time-averaged concentration a+b")
fig.text(0.125, -0.06, "Backdrop: expected J of constant-mean policies (darker = higher); vertical line = valley. Gray line: discovery phase up to the fork. "
         "Black dot: fork (first far-basin visit).\nColored line: after the fork; end dot: episode 125 (oracle: square after 300 exact-gradient steps). Labels are lifetime ids; "
         "the policy depends on (x, t), so these axes are summaries of a 954-parameter policy.", color=INK2, fontsize=9)
save(fig, "fig3_trajectories.png")

# ---------------------------------------------------------------- figure 4: diagnostic
eps = np.array([r["ep"] for r in p2[1:]])


def arm_series(key, arm):
    i = ARMS.index(arm)
    return np.array([r[key][i * Lc:(i + 1) * Lc] for r in p2[1:]])[:, cands]


fig, axs = plt.subplots(2, 3, figsize=(17, 8.4), gridspec_kw=dict(wspace=0.6, hspace=0.5))
panels = [("cos_g_gS", "(a) cosine: learner's update estimate\nvs TRUE gradient of expected J", "cosine (0 = unrelated)"),
          ("sign_agree_w", "(b) sign agreement, weighted by |true grad|", "fraction (0.5 = chance)"),
          ("dth_norm", "(c) realized parameter step per 5 episodes", "|delta theta|"),
          ("pred_dJ", "(d) J gained per window by the actual step\n(first order, true gradient . delta theta)", "delta J"),
          ("vgap", "(e) critic's value gap: far (x=0.55) minus near (x=0)\nper remaining step, at t=50", "o_v(0.55) - o_v(0)"),
          ("Jd", "(f) final-score J of the mean policy", "J")]
for ax, (key, title, yl) in zip(axs.flat, panels):
    for arm in SHOW:
        y = arm_series(key, arm)
        med, lo, hi = np.median(y, 1), np.percentile(y, 25, 1), np.percentile(y, 75, 1)
        ax.fill_between(eps, lo, hi, color=ARM_COL[arm], alpha=0.14, lw=0)
        ax.plot(eps, med, color=ARM_COL[arm])
    ax.set(title=title, xlabel="episodes after the fork", ylabel=yl, xlim=(0, eps[-1] + 2))
    if key == "dth_norm":
        ax.set_yscale("log")
    repel(ax, [(np.median(arm_series(key, arm), 1)[-1], ARM_LABEL[arm]) for arm in SHOW])
    if key in ("cos_g_gS", "pred_dJ", "vgap"):
        ax.axhline(0, color=MUTED, lw=1)
    if key == "sign_agree_w":
        ax.axhline(0.5, color=MUTED, lw=1)
save(fig, "fig4_diagnostic.png")

# horizon panel + oracle
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw=dict(wspace=0.3))
k = np.arange(0, 301)
ax1.plot(k, 0.99 ** k, color=S3C)
ax1.annotate("plant memory 0.99^k\n(time constant 100)", (130, 0.99 ** 130), (215, 0.62), color=INK2, fontsize=9,
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax1.plot(k, D["lam"] ** k, color=S1C)
ax1.annotate(f"actor/critic trace\nlambda^k = {D['lam']}^k (horizon 20)", (30, D["lam"] ** 30), (60, 0.42), color=INK2, fontsize=9,
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax1.plot(k, np.ones_like(k, dtype=float), color=S2C)
ax1.text(4, 1.03, "discount gamma = 1: the critic V(x, t) bootstraps to the episode end", color=INK2, fontsize=9)
ax1.axvline(T, color=MUTED, lw=1)
ax1.text(T + 4, 0.9, "episode end", color=INK2, fontsize=9)
ax1.set(title="Credit horizons vs the plant's time constant", xlabel="lag k (steps)", ylabel="weight", ylim=(0, 1.12))
orc = D["oracle_ascent"]
it = np.array([r["it"] for r in orc])
xT = np.array([np.array(r["xT"])[cands] for r in orc])
Jo = np.array([np.array(r["J"])[cands] for r in orc])
ax2.plot(it, np.median(Jo, 1), color=INK)
ax2.fill_between(it, np.percentile(Jo, 25, 1), np.percentile(Jo, 75, 1), color=INK, alpha=0.1, lw=0)
frac = (xT > XV).mean(1)
ax2.text(0.98, 0.08, f"ends at the near peak (J max 206) in all {len(cands)} forks;\nfar basin reached: {frac[-1]:.0%}", transform=ax2.transAxes,
         color=INK2, fontsize=9, ha="right")
ax2.set(title="Oracle: exact gradient ascent on expected J from each fork", xlabel="Adam steps (lr 1e-3) on the exact gradient", ylabel="final-score J (median, IQR)")
save(fig, "fig5_horizon_oracle.png")

# ---------------------------------------------------------------- summary numbers + HTML
first = {arm: {key: float(np.median(arm_series(key, arm)[0])) for key in ("cos_g_gS", "sign_agree_w", "dth_norm", "pred_dJ")} for arm in SHOW}
allwin = {arm: {key: float(np.median(arm_series(key, arm))) for key in ("cos_g_gS", "sign_agree_w")} for arm in SHOW}
retA = {a["name"]: a for a in RET["arms"]}
summary = dict(first_window=first, all_windows=allwin, oracle_far=float(frac[-1]), oracle_J=float(np.median(Jo[-1])), reps=reps,
               n_forked=len(cands), cos_gS_gD_at_fork=float(np.median(np.array(p2[0]["cos_gS_gD"])[:Lc][cands])))
(FIG / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))

img = lambda n: "data:image/png;base64," + base64.b64encode((FIG / n).read_bytes()).decode()
rows = "".join(f"<tr><td>{ARM_LABEL.get(n, n)}</td><td>{np.mean(retA[n]['ret']):.2f}</td><td>{np.mean(retA[n]['J']):.0f}</td>"
               f"<td>{retA[n]['kl_upd']:.1e}</td><td>{first[n]['cos_g_gS']:+.2f}</td><td>{allwin[n]['cos_g_gS']:+.2f}</td></tr>"
               for n in SHOW)
html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Integrator toy explainer</title>
<style>
.viz-root {{ color-scheme: light; --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e; --grid:#e6e5e0; }}

body {{ margin:0; background:#fcfcfb; }}
.viz-root {{ max-width:1100px; margin:0 auto; padding:24px; background:var(--surface-1); color:var(--text-primary);
  font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
h1 {{ font-size:22px; margin:0 0 6px; }} h2 {{ font-size:17px; margin:28px 0 6px; }}
p {{ color:var(--text-secondary); margin:4px 0 10px; max-width:80ch; }}
img {{ width:100%; height:auto; border:1px solid var(--grid); border-radius:6px; }}
table {{ border-collapse:collapse; margin:8px 0; font-variant-numeric: tabular-nums; }}
td, th {{ border-bottom:1px solid var(--grid); padding:4px 12px; text-align:right; }} td:first-child, th:first-child {{ text-align:left; }}
</style></head><body><div class="viz-root">
<h1>Integrator toy: can the learner keep a far peak it has found?</h1>
<p>Plant x' = a x + (1-a) u, 200-step episodes, a Beta-policy MLP trained by streaming actor-critic. The final score is the J of the
policy's mean action. All panels are at a=0.99 unless they say otherwise.</p>
<h2>1. The task</h2>
<p>Reward has a small peak where every episode starts and a peak three times higher at x=0.55, with a valley at x={XV:.2f} between them.
At a=0.99 the plant needs about 100 steps to follow a held action, so only a sustained push gets x over the valley inside one episode.</p>
<img src="{img('fig1_task.png')}" alt="Reward curve and plant step responses">
<h2>2. The landscape</h2>
<p>The real policy is an MLP of (x, t) with 954 parameters, so this is a 2-D slice of its landscape: policies whose Beta mean and
concentration do not depend on state. It shows the geometry. The oracle in section 4 tests the full parameter space. For constant-mean policies, J rises from the near basin, falls into a valley and only rises again past mu of about 0.3. Small steps from
the near peak go downhill toward the far peak, so plain local ascent does not lead there. Per-step noise (low concentration) barely moves x, so it does not help either.</p>
<img src="{img('fig2_landscape.png')}" alt="Heatmap of J over mean action and concentration; J(mu) curves">
<h2>3. Learning trajectories</h2>
<p>Each line is one lifetime, summarized by its policy's time-averaged mean action and concentration. Gray is the discovery phase, which
uses held parameter perturbations, up to the fork at the first far-basin visit; colored is after the fork. The three panels share forks
and common reward noise. They differ only in the optimizer.</p>
<img src="{img('fig3_trajectories.png')}" alt="Policy trajectories over the landscape for three optimizer arms">
<h2>4. Diagnostic: optimizer or credit?</h2>
<p>Every 5 episodes the learner's summed policy-gradient estimate and its realized step are compared with the exact pathwise gradient of the
expected return at the window start, computed from 128 rollouts. Bands are the interquartile range over the forked lifetimes.</p>
<img src="{img('fig4_diagnostic.png')}" alt="Cosine, sign agreement, step size, J gain, critic value gap, J over episodes">
<p><b>The decisive check.</b> The oracle runs Adam on the <i>exact</i> gradient of expected J over all 954 policy parameters, from the
same fork parameters. It reaches the far basin in {frac[-1]:.0%} of forks and settles at the near peak (median J {np.median(Jo[-1]):.0f}).
So at the fork the true local gradient points back toward the near peak, and better credit cannot keep the far peak. Momentum and lr x10
keep it because their steps are large and, in the first window, almost uncorrelated with the gradient (cosine about 0). Those noisy steps
carry the policy across the valley in J(theta). Once the policy is on the far side, the estimate tracks the true gradient
(cosine about 0.3, sign agreement about 0.67) and the critic's far-value gap holds it there. The oracle's path is also drawn in figure 3.</p>
<p>Left: the learner's credit horizons against the plant's memory. Right: exact gradient ascent on the true expected J from the same forks,
an oracle for whether local ascent with perfect credit reaches the far basin.</p>
<img src="{img('fig5_horizon_oracle.png')}" alt="Horizon kernels and oracle ascent">
<h2>Table</h2>
<table><tr><th>arm</th><th>far kept (retention run, {len(RET['arms'][0]['ret'])} forks)</th><th>final J</th><th>update KL/step</th><th>cos to true grad, first window</th><th>cos, all windows</th></tr>{rows}</table>
<p>Oracle exact ascent from the forks reaches the far basin in {frac[-1]:.0%} of them (median J {np.median(Jo[-1]):.0f}).</p>
</div></body></html>"""
(FIG / "integrator_explainer.html").write_text(html)
print("wrote", FIG / "integrator_explainer.html")
