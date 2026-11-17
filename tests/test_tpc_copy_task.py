"""tPC-RTRL element-wise contracts on the copy-task model; run through mlq, never as bare ML."""
import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
spec = importlib.util.spec_from_file_location(
    "tpc_copy_task", Path(__file__).resolve().parents[1] / "benchmarks/tpc_rtrl_v1/copy_task.py")
copy_task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(copy_task)


def setup_model():
    torch.manual_seed(3)
    device = torch.device("cuda")
    model = copy_task.RGLRU(copy_task.VOCAB, 12, 9, copy_task.VOCAB).to(device).double()
    generator = torch.Generator(device=device).manual_seed(5)
    inputs, targets = copy_task.copy_batch(4, device, generator)
    return model, inputs, targets


def gradients(model, rule, inputs, targets, iterations=2, step=1.0, momentum=0.0):
    copy_task.set_gradients(model, rule, inputs, targets, iterations, step, momentum)
    return {name: p.grad.clone() for name, p in model.named_parameters()}


def test_inference_at_small_step_recovers_bptt_direction():
    """Proposition 1's limit: small-step inference is parallel to the exact reference on recurrent parameters."""
    model, inputs, targets = setup_model()
    reference = torch.cat([g.flatten() for name, g in gradients(model, "bp_rtrl", inputs, targets).items()
                           if name in {"Lambda", "W_a", "b_a", "W_z", "b_z", "W_in", "b_in"}])
    pc = gradients(model, "tpc_rtrl", inputs, targets, iterations=2, step=1e-4)
    candidate = torch.cat([pc[name].flatten() for name in ("Lambda", "W_a", "b_a", "W_z", "b_z", "W_in", "b_in")])
    assert F.cosine_similarity(candidate, reference, dim=0, eps=1e-30) > 0.999


def test_reference_matches_finite_differences():
    """The reference stands in for BPTT, so it is checked against the loss itself."""
    model, inputs, targets = setup_model()
    grads = gradients(model, "bp_rtrl", inputs, targets)

    def loss():
        with torch.no_grad():
            return copy_task.bp_loss(model, inputs, targets, False)

    for name, parameter in model.named_parameters():
        index = (0,) * parameter.dim()
        original = parameter.data[index].item()
        parameter.data[index] = original + 1e-6
        above = loss()
        parameter.data[index] = original - 1e-6
        below = loss()
        parameter.data[index] = original
        assert torch.isclose(grads[name][index], (above - below) / 2e-6, rtol=1e-4, atol=1e-8), name


def test_direct_readout_gives_recurrent_credit_at_one_iteration():
    """The paper's K=1 copy model: no intermediate latent stands between the state and its output."""
    torch.manual_seed(3)
    device = torch.device("cuda")
    model = copy_task.RGLRU(copy_task.VOCAB, 12, 0, copy_task.VOCAB).to(device).double()
    inputs, targets = copy_task.copy_batch(4, device, torch.Generator(device=device).manual_seed(5))
    assert gradients(model, "tpc_rtrl", inputs, targets, iterations=1)["Lambda"].abs().max() > 0
    full = gradients(model, "bp_rtrl", inputs, targets)
    small = gradients(model, "tpc_rtrl", inputs, targets, iterations=1, step=1e-4)
    for name in ("Lambda", "W_in"):
        assert F.cosine_similarity(small[name].flatten(), full[name].flatten(), dim=0, eps=1e-30) > 0.999, name


def test_one_step_rule_differs_from_full_history():
    model, inputs, targets = setup_model()
    full = gradients(model, "tpc_rtrl", inputs, targets)
    short = gradients(model, "tpc", inputs, targets)
    assert not torch.allclose(full["Lambda"], short["Lambda"])
    assert torch.allclose(full["read.weight"], short["read.weight"])


def test_readout_uses_forward_update_values():
    """One iteration moves only the readout latent: the read layer and head learn, the recurrence does not."""
    model, inputs, targets = setup_model()
    grads = gradients(model, "tpc_rtrl", inputs, targets, iterations=1, step=1.0)
    assert grads["Lambda"].abs().max() == 0
    assert grads["read.weight"].abs().max() > 0
    assert grads["head.weight"].abs().max() > 0
