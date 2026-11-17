"""MW horizon v4: mw_min v5 plus no-grad entropy tags; training must stay v5's bitwise."""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
from torch.distributions import Beta

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dynamo resolves compiled functions' globals through their module
    spec.loader.exec_module(module)
    return module


MW = load("mw_horizon_v4", "cleanrl/meta_writer/ppo_continuous_action_mw_horizon_v4.py")
V5 = load("mw_min_v5_for_horizon_v4", "cleanrl/meta_writer/ppo_continuous_action_mw_min_v5.py")

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_policy_entropy_is_the_probes_per_agent_mean_in_ppo_units():
    gen = torch.Generator(device="cuda").manual_seed(0)
    agents, envs, steps, act = 2, 3, 5, 6
    alpha = 1 + 5 * torch.rand(agents * envs, steps, act, device="cuda", generator=gen)
    beta = 1 + 5 * torch.rand(agents * envs, steps, act, device="cuda", generator=gen)

    class Meta:
        log_action_scale = torch.log(torch.full((act,), 2.0, device="cuda"))

    entropy = MW.policy_entropy(Meta, alpha, beta, agents)
    for k in range(agents):
        rows = slice(k * envs, (k + 1) * envs)
        expected = (Beta(alpha[rows], beta[rows]).entropy().sum(-1) + act * math.log(2.0)).mean()
        torch.testing.assert_close(entropy[k], expected, rtol=1e-6, atol=1e-6)


E, T, ITERATIONS = 4, 128, 6


@pytest.mark.parametrize("unroll", (1, 3))
def test_training_is_v5s_bitwise_and_the_entropy_tags_are_logged(tmp_path, monkeypatch, unroll):
    monkeypatch.chdir(tmp_path)
    common = dict(num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2, compile=False,
                  total_timesteps=E * (1000 + ITERATIONS * T), adam_features=True, unroll=unroll,
                  meta_learning_rate=1e-3)
    ours = read_scalars(Path(MW.main(MW.Args(exp_name="ours", **common))))
    theirs = read_scalars(Path(V5.main(V5.Args(exp_name="theirs", **common))))
    for tag, values in theirs.items():
        if not tag.startswith(("timing/", "charts/SPS", "charts/population_SPS", "perf/")):
            assert ours[tag] == values, tag
    for tag in ("entropy/H", "entropy/write_dH", "entropy/write_raises"):
        assert len(ours[tag]) == ITERATIONS and all(math.isfinite(v) for _, v in ours[tag]), tag
    assert {v for _, v in ours["entropy/write_raises"]} <= {0.0, 1.0}
    # The first write is the identity (zero heads): no entropy change; later writes move it.
    assert ours["entropy/write_dH"][0][1] == 0.0
    assert any(v != 0.0 for _, v in ours["entropy/write_dH"][2:])
