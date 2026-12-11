"""Regression tests for the editable SepClip trainer and its launcher."""

import copy
import shlex

import pytest
import torch

from cleanrl import ppo_continuous_action_sepclip_base_v5 as base
from cleanrl.shared.rollout_update import RolloutUpdate
from scripts import sepclip


def test_new_experiment_is_standalone_and_exclusive(tmp_path, monkeypatch):
    source = sepclip.trainer(sepclip.BASE).read_text()
    monkeypatch.setattr(sepclip, "ROOT", tmp_path)
    (tmp_path / "cleanrl").mkdir()
    sepclip.trainer(sepclip.BASE).write_text(source)
    created = sepclip.create("my_critic_v1", "A new target\nshould help.")
    assert created.read_text().endswith(source[source.index("import os") :])
    compile(created.read_text(), str(created), "exec")
    with pytest.raises(FileExistsError):
        sepclip.create("my_critic_v1", "avoid overwrite")
    with pytest.raises(ValueError):
        sepclip.create("../outside_v1", "invalid")


@pytest.mark.parametrize("profile,limit,threads", [("solo", "1", "8"), ("sweep", "6", "2")])
def test_queue_profiles(profile, limit, threads, capsys):
    sepclip.main(["submit", sepclip.BASE, "--profile", profile, "--dry-run", "--", "--splitk-chunks", "0"])
    command = shlex.split(capsys.readouterr().out)
    assert command[:2] == ["mlq", "submit"]
    assert command[command.index("--max-parallel-runs") + 1] == limit
    assert command[command.index("--env-threads") + 1] == threads
    assert command[-2:] == ["--splitk-chunks", "0"]
    with pytest.raises(SystemExit):
        sepclip.main(["submit", sepclip.BASE, "--dry-run", "--", "--seed=2"])


def test_minibatch_count_must_match_capture():
    with pytest.raises(ValueError, match="divide"):
        base.validate_args(base.Args(num_minibatches=6000))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_auxiliary_objective_uses_current_fields_and_permutation():
    torch.manual_seed(1)
    reference = torch.nn.Linear(3, 1, device="cuda")
    model = copy.deepcopy(reference)
    expected = torch.optim.Adam(reference.parameters(), lr=0.001, fused=True, capturable=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, fused=True)
    x = torch.randn(16, 3, device="cuda")
    target = torch.randn(16, device="cuda")
    weight = torch.ones_like(target)

    def loss(x, target, weight):
        objective = ((model(x).flatten() - target).square() * weight).mean()
        return objective, objective.detach()

    fields = {"x": x, "weight": weight, "target": target}
    opts = {"modules": (model,), "max_grad_norm": 0.5}
    for invalid in (((model.weight,),), ((model.weight, model.bias), (model.bias,))):
        with pytest.raises(ValueError, match="partition"):
            RolloutUpdate(loss, optimizer, fields, 8, clip_groups=invalid, **opts)
    update = RolloutUpdate(loss, optimizer, fields, 8, clip_groups=(tuple(model.parameters()),), **opts)
    for i in range(3):
        if i:
            with pytest.raises(ValueError, match="fields"):
                update.stage(x=x, target=target)
            with pytest.raises(ValueError, match="weight"):
                update.stage(x=x, target=target, weight=weight[:1])
            with pytest.raises(RuntimeError, match="Stage"):
                update(torch.arange(8, device="cuda"))
            weight = torch.rand_like(weight)
            update.stage(x=x, target=target, weight=weight)
        for rows in torch.randperm(16, device="cuda").split(8):
            expected.zero_grad()
            value = ((reference(x[rows]).flatten() - target[rows]).square() * weight[rows]).mean()
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.5, foreach=True)
            expected.step()
            actual, norms = update(rows)
            torch.testing.assert_close(actual, value)
            torch.testing.assert_close(norms[0], norm)
            for a, b in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(a, b)


def test_timing_uses_only_the_attempt_window(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(sepclip, "ROOT", tmp_path)
    for timestamp in (12, 100, 123):
        (tmp_path / "runs" / f"HalfCheetah-v4__trial__1__{timestamp}").mkdir(parents=True)
    info = {
        "state": "succeeded",
        "cwd": str(tmp_path),
        "args": ["--env-id", "HalfCheetah-v4", "--exp-name", "trial", "--seed", "1"],
        "attempts": [{"createdAt": 99000, "finishedAt": 110000}],
    }

    def query(cmd, text):
        return json.dumps(info) if cmd[1] == "show" else "real 10.32\nuser 40.45\n"

    monkeypatch.setattr(sepclip.subprocess, "check_output", query)
    path, elapsed = sepclip.timed_run("42")
    assert path.name.endswith("__100") and elapsed == 10.32
    info["attempts"][0]["finishedAt"] = 124000
    with pytest.raises(ValueError, match="Expected one run"):
        sepclip.timed_run("42")
