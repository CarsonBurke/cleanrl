"""Is a run of td7_practice_stack_v3 what RECORDING.md says? Only from the files of its folders; the learner and hc_lives.c are not used.
acts    from the logged w, the saved weights (save_freq = 1000: those of every episode) and the arm's seed, the acts of every trained step again
books   steps.npy against holds.npz and episodes.jsonl; units of the wants against the recorded random steps
usage: python benchmarks/whole_life_v1/check_recording.py EXP_NAME [ROOT of runs/]"""

import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.td7.selves import td7_practice_value_v11 as single  # noqa: E402

torch.set_num_threads(1)
name, root = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "."
SENSE, PAY = single.make_sense(range(8)), np.eye(18, dtype=np.float32)[0]


def model(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    encoder, actor = single.Encoder(25, 6), single.Actor(25, 6, 18, state_dependent=True)
    encoder.load_state_dict(saved["fixed_encoder"]), actor.load_state_dict(saved["actor"])
    policy = single.HostPolicy(encoder, actor)
    policy.refresh()
    return policy, saved


for run in sorted(glob.glob(f"{root}/runs/HalfCheetah-v4__{name}_*__*__*")):
    arm = re.search(rf"__{name}_(.+)__\d+__\d+$", run)[1]
    kind = arm.split("_")[0]
    x = np.load(f"{run}/steps.npy", mmap_mode="r")
    lived = int((x["episode"] > 0).sum())
    x, step = x[:lived], np.arange(lived)
    episodes = [json.loads(line) for line in open(f"{run}/episodes.jsonl")]
    ends = np.array([e["step"] for e in episodes])
    assert ends[-1] == lived and [e["steps"] for e in episodes] == np.bincount(x["episode"])[1:].tolist()
    assert np.allclose(np.add.reduceat(x["pay"].astype(float), np.r_[0, ends[:-1]]), [e["pay"] for e in episodes], atol=0.01)
    assert (x["place"] == step - np.r_[0, ends[:-1]][x["episode"] - 1]).all() and x["broke"].sum() == sum(e["broke"] for e in episodes)
    inside = x["place"][1:] > 0
    gap = np.abs((x["obs"][1:] - x["obs"][:-1] - x["change"][:-1])[inside]).max()
    line = f"{arm}: {lived} steps, {len(episodes)} episodes, {int(x['broke'].sum())} broken; steps join to {gap:.0e}"
    h = None
    if kind in ("acts", "practice"):
        h = np.load(f"{run}/holds.npz")
        want = np.full(lived, -1)
        for i, (a, b) in enumerate(zip(h["start"], h["stop"])):
            want[a:b] = i
        assert (x["hold"] == want).all() and h["start"][0] == h["begin"]
        random = x[: int(h["begin"])]
        assert (x["episode"][int(h["begin"])] - 1) * 1000 >= h["begin"]
        line += f"; {len(np.unique(want[want >= 0]))} holds begun, share held {(x['hold'][int(h['begin']):] >= 0).mean():.2f}"
    else:
        assert (x["hold"] == -1).all()
    if kind == "practice":
        assert np.allclose(h["pay_spread"], random["pay"].std(ddof=1), rtol=1e-4) and np.allclose(h["change_spread"], np.sqrt((random["change"].astype(float) ** 2).mean(0)), rtol=1e-4)
    # The noise is the arm's generator's: in the acting kinds one uniform per step comes before it (the turn of selves, which the control never takes).
    rng, eps, starts = np.random.default_rng(int(run.split("__")[-2])), np.zeros((lived, 6), np.float32), 26000
    for t in range(lived):
        if kind != "practice":
            rng.random()
        if t >= starts:
            eps[t] = rng.standard_normal((1, 6), dtype=np.float32)[0]
    worst = plain = 0.0
    size, tried = [], 0
    if kind == "acts":
        w, scale = h["w"].reshape(-1, 256, 6), h["scale"]
    for e, end in zip(episodes, ends):
        begin = end - e["steps"]
        file = f"{run}/pay_{begin}.cleanrl_model"
        if begin < starts or not os.path.exists(file):
            continue
        y, (policy, saved) = x[begin:end], model(file)
        state, held = SENSE(y["obs"].astype(np.float64)), y["hold"]
        wants = np.repeat(PAY[None], len(y), 0)
        if kind == "practice":
            wants[held >= 0] = h["w"][held[held >= 0]]
            scales = saved["change_scale"].numpy()
            assert np.allclose(scales, h["pay_spread"] / h["change_spread"], rtol=1e-4), "units moved"
        mu, log_std = policy(state, wants)
        push = np.zeros_like(mu)
        if kind == "acts":
            features = np.cos((state - h["state_mean"]) / h["state_spread"] @ h["features_in"] + h["features_bias"])
            for i in np.unique(held[held >= 0]):
                push[held == i] = scale * features[held == i] @ w[i]
            size.append(push[held >= 0])
        act = lambda mean: np.clip(mean + np.exp(log_std) * eps[begin:end], -1, 1)  # noqa: E731
        worst, tried = max(worst, np.abs(act(mu + push) - y["action"]).max()), tried + len(y)
        without = policy(state, np.repeat(PAY[None], len(y), 0))[0] if kind == "practice" else mu
        if (held >= 0).any():
            plain = max(plain, np.abs(act(without) - y["action"])[held >= 0].max())
    line += f"; acts of {tried} steps again to {worst:.1e}" + (f" (without w {plain:.1e})" if h else "")
    if size:
        size = np.concatenate(size)
        line += f"; rms of f {np.sqrt((size**2).mean()):.3f}"
    print(line, flush=True)
