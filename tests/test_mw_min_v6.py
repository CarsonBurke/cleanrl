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


MW = load("mw_min_v6")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]


@pytest.mark.parametrize("inputs,modules", [("all", {"adam_m_in", "adam_v_in", "adam_direction_in", "adam_direction_gate"}),
                                            ("direction", {"adam_direction_in", "adam_direction_gate"}),
                                            ("second_moment", {"adam_v_in"})])
def test_adam_inputs_select_the_writer_modules(inputs, modules):
    args = MW.Args(writer_dim=32, adam_features=True, adam_inputs=inputs)
    writer = MW.Writer(100, 32, 1, "both", MW.extra_features(args))
    assert {name for name, _ in writer.named_children() if name.startswith("adam")} == modules


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.mark.parametrize("inputs", ["direction", "second_moment"])
def test_compiled_adam_input_arms_end_to_end(tmp_path, monkeypatch, inputs):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="arm", num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, adam_features=True,
                   adam_inputs=inputs)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert scalars["meta/meta_steps"][-1][1] == iterations - 1
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert ("write/adam_direction_route_share" in scalars) == (inputs == "direction")
