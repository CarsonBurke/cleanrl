"""Plot recorded SALE pathwise-study learning curves; execute through mlq.

No model loading or inference. Uses exact seed-1 variant names and disjoint
100k-step bins. Missing runs/metrics remain absent, including the reference's
unavailable post-update KL (its minibatch KL has different semantics).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _runs import RunScalars, find_runs, latest_per_variant

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = (
    ("q_contrast_v1_ppo_ref", "PPO reference", "#333333", "-"),
    ("q_sale_v9_fresh_gae", "SALE + GAE actor", "#228833", "-"),
    ("q_sale_v11_td7_fresh_u16", "v11 fresh Q, 16 passes", "#4477aa", ":"),
    ("q_sale_v11_td7_replay_u16", "v11 replay Q, 16 passes", "#aa3377", ":"),
    ("q_sale_v12_fresh_pathwise", "v12 fresh pathwise", "#4477aa", "-"),
    ("q_sale_v12_replay_pathwise", "v12 replay pathwise", "#aa3377", "-"),
    ("q_sale_v12_fresh_postfit_q", "v12 fresh post-fit Q", "#ee7733", "-."),
    ("q_sale_v12_fresh_pathwise_u4", "v12 fresh pathwise, 4 passes", "#009988", "--"),
)
MODULES = {
    "q_contrast_v1_ppo_ref": "ppo_continuous_action_q_contrast_v1.py",
    "q_sale_v9_fresh_gae": "ppo_continuous_action_q_sale_fast_v9.py",
    "q_sale_v11_td7_fresh_u16": "ppo_continuous_action_q_sale_td7_update_v11.py",
    "q_sale_v11_td7_replay_u16": "ppo_continuous_action_q_sale_td7_update_v11.py",
    **{variant: "ppo_continuous_action_q_sale_pathwise_v12.py" for variant, *_ in VARIANTS if "v12" in variant},
}
RETURN = "charts/episodic_return"
ENTROPY = "losses/entropy"
KL = "losses/post_update_kl"
STD = "policy/std_mean"
SPS = "charts/SPS"
TAGS = (RETURN, ENTROPY, KL, STD, SPS)
BIN_WIDTH = 100_000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def event_metadata(path):
    return [{"path": str(p.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            for p in sorted(path.glob("events.out.tfevents.*")) for stat in (p.stat(),)]


def scalar_snapshot(series):
    """Hash exactly the scalar arrays used, independently of live file appends."""
    digest = hashlib.sha256()
    for tag in TAGS:
        steps, values = series[tag]
        name = tag.encode()
        digest.update(len(name).to_bytes(8, "little"))
        digest.update(name)
        digest.update(len(steps).to_bytes(8, "little"))
        digest.update(np.asarray(steps, dtype="<i8").tobytes())
        digest.update(np.asarray(values, dtype="<f8").tobytes())
    return digest.hexdigest()


def binned(steps, values):
    finite = np.isfinite(steps) & np.isfinite(values) & (steps >= 0)
    steps, values = steps[finite], values[finite]
    result = {"bin_start_step": [], "mean_step": [], "mean": [], "count": []}
    for index in np.unique(steps//BIN_WIDTH):
        selected = steps//BIN_WIDTH == index
        result["bin_start_step"].append(int(index*BIN_WIDTH))
        result["mean_step"].append(float(steps[selected].mean()))
        result["mean"].append(float(values[selected].mean()))
        result["count"].append(int(selected.sum()))
    return result


def trainer_elapsed(series):
    """Recover the trainer's own pre-warmup elapsed timer, without queue time.

    The audited sources log SPS = global_step/(now-start_time). All four
    place start_time immediately before phase warmup. Values include warmup
    and later training/checkpoint costs; earlier process/model setup is absent.
    """
    steps, sps = series[SPS]
    valid = (steps > 0) & np.isfinite(sps) & (sps > 0)
    steps, elapsed = steps[valid], steps[valid]/sps[valid]
    if len(steps) < 2:
        return {"available": False, "reason": "fewer than two valid cumulative SPS anchors"}
    # Restarts/clock inconsistencies cannot silently become a fabricated clock.
    if np.any(np.diff(steps) <= 0) or np.any(np.diff(elapsed) < -1e-3):
        return {"available": False, "reason": "non-increasing steps or regressing reconstructed trainer elapsed time"}
    return {"available": True, "source": "step / charts/SPS",
            "anchor_steps": steps.tolist(), "anchor_seconds": elapsed.tolist(),
            "origin": "time.perf_counter immediately before stochastic phase warmup",
            "excluded": "queue wait and process/model setup before the trainer timer",
            "includes": "phase warmup and subsequent training, evaluation/logging/checkpoint costs charged to this timer",
            "interpolation": "linear between cumulative-SPS anchors; no extrapolation"}


def choose_runs(runs_dir, explicit):
    overrides = {}
    expected = {variant for variant, *_ in VARIANTS}
    for value in explicit:
        name, separator, path = value.partition("=")
        if not separator or name not in expected:
            raise ValueError("--run requires an exact study VARIANT=PATH")
        if name in overrides:
            raise ValueError(f"duplicate --run for {name}")
        overrides[name] = Path(path)
    chosen = {}
    candidates = find_runs([runs_dir], list(expected), "HalfCheetah-v4")
    for variant, *_ in VARIANTS:
        exact = [p for p in candidates if len(p.name.split("__")) == 4
                 and p.name.split("__")[:3] == ["HalfCheetah-v4", variant, "1"]]
        if variant in overrides:
            path = overrides[variant]
            if not path.is_dir() or path.name.split("__")[:3] != ["HalfCheetah-v4", variant, "1"]:
                raise ValueError(f"explicit path must be the matching seed-1 run: {path}")
        else:
            latest = latest_per_variant(exact)
            path = latest[0] if latest else None
        chosen[variant] = (path, exact)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT/"runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks/q_sale_v12/learning_figures")
    parser.add_argument("--run", action="append", default=[], metavar="VARIANT=PATH",
                        help="pin a run instead of choosing the latest exact seed-1 variant")
    cli = parser.parse_args()
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    selection = choose_runs(cli.runs_dir, cli.run)
    manifest = {
        "script": str(Path(__file__).resolve()), "script_sha256": sha(__file__),
        "scalar_reader_sha256": sha(ROOT/"scripts/_runs.py"),
        "snapshot_unix_time": time.time(), "runs_dir": str(cli.runs_dir.resolve()),
        "environment": "HalfCheetah-v4", "seed": 1,
        "selection": "latest timestamp among exact variant AND seed1 matches, unless explicitly pinned",
        "binning": {"width_steps": BIN_WIDTH, "intervals": "[k*100000, (k+1)*100000)",
                    "x": "mean of observed steps in each nonempty bin", "y": "arithmetic mean of finite logged observations",
                    "partial_bins": "included, with observed sample counts; no rolling overlap or empty-bin interpolation"},
        "limits": ["Single seed; descriptive curves do not estimate across-seed uncertainty.",
                   "Elapsed wall time reflects each trainer's actual concurrent machine conditions, not an isolated throughput benchmark.",
                   "Wall-time return positions interpolate timer anchors at the mean step of each observed return bin; they are not exact episode event timestamps.",
                   "Logged entropy aggregates optimizer minibatches (PPO reference: last minibatch; SALE: update mean), not a common post-update evaluation distribution.",
                   "PPO reference does not log full-rollout post-update KL; its final-minibatch exact_kl is intentionally absent from that panel."],
        "runs": {},
    }
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    std_fig, std_ax = plt.subplots(figsize=(9, 5))
    handles = []
    std_available = False
    for variant, label, color, linestyle in VARIANTS:
        path, candidates = selection[variant]
        record = {"available": path is not None, "label": label,
                  "color": color, "linestyle": linestyle,
                  "candidate_paths": [str(p.resolve()) for p in candidates]}
        manifest["runs"][variant] = record
        if path is None:
            continue
        record["path"] = str(path.resolve())
        record["selection"] = "explicit" if any(v.startswith(variant+"=") for v in cli.run) else "latest exact seed1"
        record["event_files_before_read"] = event_metadata(path)
        run = RunScalars(path, set(TAGS))
        series = {tag: tuple(a.copy() for a in run.series(tag)) for tag in TAGS}
        record["event_files_after_read"] = event_metadata(path)
        record["input_scalar_snapshot_sha256"] = scalar_snapshot(series)
        record["snapshot_note"] = "scalar hash covers exact arrays below; live event files may append while reading"
        record["raw_series"] = {tag: {"steps": steps.tolist(),
            "values": [float(v) if np.isfinite(v) else None for v in values]}
            for tag, (steps, values) in series.items()}
        source = ROOT/"cleanrl"/MODULES[variant]
        record["trainer_source"] = {"path": str(source), "sha256": sha(source)}
        record["series"] = {}
        for tag, ax in ((RETURN, axes[0, 0]), (ENTROPY, axes[1, 0]), (KL, axes[1, 1])):
            steps, values = series[tag]
            if tag == KL:
                record["post_kl_nonpositive_raw_observations"] = int((np.isfinite(values) & (values <= 0)).sum())
            bins = binned(steps, values)
            record["series"][tag] = bins
            if bins["mean"]:
                x, y = np.asarray(bins["mean_step"])/1e6, np.asarray(bins["mean"])
                if tag == KL:
                    record["post_kl_nonpositive_bin_means_omitted_on_log_axis"] = int((y <= 0).sum())
                    # Preserve zeros in bin means, but never invent an epsilon
                    # for log plotting. NaN makes a visible gap without a bridge.
                    y = np.where(y > 0, y, np.nan)
                line, = ax.plot(x, y,
                                color=color, ls=linestyle, lw=1.9, label=label)
                if tag == RETURN:
                    handles.append(line)
        elapsed = trainer_elapsed(series)
        record["trainer_elapsed"] = elapsed
        returns = record["series"][RETURN]
        if elapsed["available"] and returns["mean"]:
            return_steps = np.asarray(returns["mean_step"])
            valid = (return_steps >= elapsed["anchor_steps"][0]) & (return_steps <= elapsed["anchor_steps"][-1])
            seconds = np.interp(return_steps[valid], elapsed["anchor_steps"], elapsed["anchor_seconds"])
            return_values = np.asarray(returns["mean"])[valid]
            axes[0, 1].plot(seconds/60, return_values, color=color, ls=linestyle, lw=1.9)
            elapsed["binned_return_steps"] = return_steps[valid].tolist()
            elapsed["binned_return_seconds"] = seconds.tolist()
            elapsed["binned_return_means"] = return_values.tolist()
            elapsed["bins_outside_anchor_range_excluded"] = int((~valid).sum())
        std = binned(*series[STD])
        record["series"][STD] = std
        if std["mean"]:
            std_available = True
            std_ax.plot(np.asarray(std["mean_step"])/1e6, std["mean"], color=color, ls=linestyle, lw=1.9, label=label)
        record["missing_metrics"] = [tag for tag in TAGS if not len(series[tag][0])]
    axes[0, 0].set(xlabel="Environment steps (millions)", ylabel="Episode return", title="Learning by environment interaction")
    axes[0, 1].set(xlabel="Trainer elapsed minutes (includes phase warmup)", ylabel="Episode return",
                   title="Learning by recorded trainer time; queue/setup excluded")
    axes[1, 0].set(xlabel="Environment steps (millions)", ylabel="Logged differential entropy (sum over actions)", title="Policy dispersion: logged actor entropy")
    axes[1, 1].set(xlabel="Environment steps (millions)", ylabel="Post-update KL (behavior to updated policy)",
                   title="Full-rollout post-update KL; reference unavailable", yscale="log")
    for ax in axes.flat:
        ax.grid(alpha=.22)
        if not ax.lines:
            ax.text(.5, .5, "No recorded observations", transform=ax.transAxes, ha="center", va="center")
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .965),
                   ncol=2, frameon=False, fontsize=10)
    fig.suptitle("HalfCheetah-v4 · seed 1 · disjoint 100k-step means", y=.995, fontsize=13)
    fig.text(.5, .012, "Single-seed descriptive curves. Missing runs/metrics remain absent. Trainer time is step/SPS, interpolated without extrapolation.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .86))
    output = cli.output_dir/"pathwise_learning.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    if std_available:
        std_ax.set(xlabel="Environment steps (millions)", ylabel="Mean physical action standard deviation",
                   title="HalfCheetah-v4, seed 1: post-update Beta policy dispersion")
        std_ax.grid(alpha=.22)
        std_ax.legend(frameon=False, fontsize=9)
        std_fig.tight_layout()
        std_fig.savefig(cli.output_dir/"pathwise_policy_std.png", dpi=180)
    plt.close(std_fig)
    manifest["figures"] = [str(output.resolve())]
    if std_available:
        manifest["figures"].append(str((cli.output_dir/"pathwise_policy_std.png").resolve()))
    snapshot = hashlib.sha256()
    for variant, *_ in VARIANTS:
        record = manifest["runs"][variant]
        snapshot.update(variant.encode())
        snapshot.update(record.get("path", "MISSING").encode())
        snapshot.update(record.get("input_scalar_snapshot_sha256", "MISSING").encode())
    manifest["input_snapshot_sha256"] = snapshot.hexdigest()
    (cli.output_dir/"pathwise_learning.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"output": str(output), "input_snapshot_sha256": manifest["input_snapshot_sha256"],
                      "available_variants": [v for v, record in manifest["runs"].items() if record["available"]]}), flush=True)


if __name__ == "__main__":
    main()
