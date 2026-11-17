import importlib.util
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"cleanrl/meta_writer/ppo_continuous_action_{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW = load("mw_min_v10")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def run(tmp_path, monkeypatch, name, **overrides):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name=name, num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, adam_features=True, pointwise=True,
                   **overrides)
    return read_scalars(Path(MW.main(args)))


def test_pointwise_learning_rate_grows_its_route_faster(tmp_path, monkeypatch):
    slow = run(tmp_path, monkeypatch, "slow")
    fast = run(tmp_path, monkeypatch, "fast", pointwise_learning_rate=1e-3)
    for scalars in (slow, fast):
        assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
        assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert fast["write/pointwise_route_share"][-1][1] > 10 * slow["write/pointwise_route_share"][-1][1]


def test_validation_rejects_negative_rate():
    with pytest.raises(ValueError):
        MW.validate_args(MW.Args(pointwise_learning_rate=-1.0))
