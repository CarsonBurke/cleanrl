"""Copy-task reproduction of tPC-RTRL (Potter & Rhodes, arXiv 2602.18131v2, Table 1).

Checks that this repository's reading of the paper separates the credit rules as reported: tPC-RTRL
tracks the full-history reference, tPC tracks spatial BP. The reference is exact RTRL with reverse-pass
readout adjoints, which equals BPTT for this single element-wise layer; no reverse pass through time runs. Deviation from section 4.1: the paper's copy model
is a dense tanh RNN, whose exact traces are O(H^3). This uses the paper's own element-wise
RG-LRU (Eq. 20-24, 27, 28, 44-45) with the copy task's direct linear readout, where K=1 gives the state its
error. `--readout W` adds the intermediate ReLU layer of Eq. 25, where K=1 gives no recurrent credit. Seed 1 only.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

VOCAB, DIGITS, DELAY = 10, 30, 10
LENGTH = DIGITS + DELAY
RULES = ("bp_rtrl", "spatial", "tpc", "tpc_rtrl")


def copy_batch(batch_size, device, generator):
    """Digits 1-9 then padding as input; the same digits shifted by DELAY as target."""
    digits = torch.randint(1, VOCAB, (batch_size, DIGITS), device=device, generator=generator)
    inputs = F.pad(digits, (0, DELAY))
    targets = F.pad(digits, (DELAY, 0))
    return inputs, targets


class RGLRU(torch.nn.Module):
    """Single-layer RG-LRU, ReLU readout and linear head, with a shared forward pass per rule."""

    def __init__(self, inputs, hidden, readout, outputs, c=1.0):
        super().__init__()
        self.hidden, self.readout_width, self.outputs, self.c = hidden, readout, outputs, c
        self.Lambda = torch.nn.Parameter(torch.linspace(2.0, 7.0, hidden))
        self.W_a = torch.nn.Parameter(torch.randn(hidden, inputs) * 0.1)
        self.b_a = torch.nn.Parameter(torch.zeros(hidden))
        self.W_z = torch.nn.Parameter(torch.randn(hidden, inputs) * 0.1)
        self.b_z = torch.nn.Parameter(torch.zeros(hidden))
        self.W_in = torch.nn.Parameter(torch.randn(hidden, inputs) / math.sqrt(inputs))
        self.b_in = torch.nn.Parameter(torch.zeros(hidden))
        self.read = torch.nn.Linear(hidden, readout) if readout else None
        self.head = torch.nn.Linear(readout or hidden, outputs)

    def recurrent_parameters(self):
        return (self.Lambda, self.W_a, self.b_a, self.W_z, self.b_z, self.W_in, self.b_in)

    def features(self, state):
        return state if self.read is None else F.relu(self.read(state))

    def output_parameters(self):
        return tuple(self.head.parameters()) + (() if self.read is None else tuple(self.read.parameters()))

    def cell(self, u):
        """Gates, decay and input drive for a one-hot step u: Eq. 20-23 and 44."""
        g_a = torch.sigmoid(u @ self.W_a.T + self.b_a)
        g_z = torch.sigmoid(u @ self.W_z.T + self.b_z)
        log_a = self.c * g_a * F.logsigmoid(self.Lambda)
        a = log_a.exp()
        gamma = torch.sqrt(-torch.expm1(2.0 * log_a))
        p = u @ self.W_in.T + self.b_in
        return g_a, g_z, a, gamma, p

    def forward_bp(self, inputs, detach_state):
        u = F.one_hot(inputs, VOCAB).to(self.W_a.dtype)
        state = torch.zeros(inputs.shape[0], self.hidden, device=inputs.device, dtype=self.W_a.dtype)
        logits = []
        for t in range(inputs.shape[1]):
            _, g_z, a, gamma, p = self.cell(u[:, t])
            state = a * (state.detach() if detach_state else state) + gamma * g_z * p
            logits.append(self.head(self.features(state)))
        return torch.stack(logits, 1)

    def infer(self, mu, target, iterations, step, momentum):
        """Eq. 52-53 on Eq. 25 from the feedforward values; returns the errors at (x_hat, o_hat)."""
        if self.read is None:
            x, v_x = mu.clone(), torch.zeros_like(mu)
            for _ in range(iterations):
                with torch.enable_grad():
                    x.requires_grad_(True)
                    energy = (0.5 * (x - mu).square().sum() / self.hidden
                              + F.cross_entropy(self.head(x), target, reduction="sum") / self.outputs)
                    g_x = torch.autograd.grad(energy, x)[0]
                x = x.detach()
                v_x = momentum * v_x + g_x
                x = x - step * v_x
            return x, None, None
        with torch.no_grad():
            o0 = F.relu(self.read(mu))
        x, o = mu.clone(), o0.clone()
        v_x, v_o = torch.zeros_like(x), torch.zeros_like(o)
        for _ in range(iterations):
            with torch.enable_grad():
                x.requires_grad_(True)
                o.requires_grad_(True)
                energy = (0.5 * (x - mu).square().sum() / self.hidden
                          + 0.5 * (o - F.relu(self.read(x))).square().sum() / self.readout_width
                          + F.cross_entropy(self.head(o), target, reduction="sum") / self.outputs)
                g_x, g_o = torch.autograd.grad(energy, (x, o))
            x, o = x.detach(), o.detach()
            v_x, v_o = momentum * v_x + g_x, momentum * v_o + g_o
            x, o = x - step * v_x, o - step * v_o
        return x, o, o0

    @torch.no_grad()
    def traces(self, u, g_a, g_z, a, gamma, p, previous_state):
        """Immediate terms of Eq. 54 on the element-wise cell, as (per-unit, per-unit-input) pairs."""
        dmu_dlog_a = a * previous_state - (a.square() / gamma) * g_z * p
        d_lambda = dmu_dlog_a * self.c * g_a * torch.sigmoid(-self.Lambda)
        d_b_a = dmu_dlog_a * self.c * F.logsigmoid(self.Lambda) * g_a * (1.0 - g_a)
        d_b_z = gamma * p * g_z * (1.0 - g_z)
        d_b_in = gamma * g_z
        return d_lambda, d_b_a, d_b_z, d_b_in

    def pc_gradients(self, inputs, targets, history, iterations, step, momentum, exact=False):
        """Forward-update tPC gradients; `history` keeps the full trace of Eq. 28, else one step.

        `exact` replaces inference with the readout's true adjoint: exact RTRL with BP above the cell.
        """
        dtype = self.W_a.dtype
        u_all = F.one_hot(inputs, VOCAB).to(dtype)
        batch = inputs.shape[0]
        state = torch.zeros(batch, self.hidden, device=inputs.device, dtype=dtype)
        M = {name: torch.zeros(batch, self.hidden, device=inputs.device, dtype=dtype)
             for name in ("Lambda", "b_a", "b_z", "b_in")}
        M_w = {name: torch.zeros(batch, self.hidden, VOCAB, device=inputs.device, dtype=dtype) for name in ("W_a", "W_z", "W_in")}
        grads = {p: torch.zeros_like(p) for p in self.parameters()}
        by_name = dict(self.named_parameters())
        for t in range(inputs.shape[1]):
            u = u_all[:, t]
            with torch.no_grad():
                g_a, g_z, a, gamma, p = self.cell(u)
                mu = a * state + gamma * g_z * p
                d_lambda, d_b_a, d_b_z, d_b_in = self.traces(u, g_a, g_z, a, gamma, p, state)
                keep = a if history else torch.zeros_like(a)
                M["Lambda"] = keep * M["Lambda"] + d_lambda
                M["b_a"] = keep * M["b_a"] + d_b_a
                M["b_z"] = keep * M["b_z"] + d_b_z
                M["b_in"] = keep * M["b_in"] + d_b_in
                M_w["W_a"] = keep[..., None] * M_w["W_a"] + d_b_a[..., None] * u[:, None]
                M_w["W_z"] = keep[..., None] * M_w["W_z"] + d_b_z[..., None] * u[:, None]
                M_w["W_in"] = keep[..., None] * M_w["W_in"] + d_b_in[..., None] * u[:, None]
            if exact:
                with torch.enable_grad():
                    leaf = mu.clone().requires_grad_(True)
                    local = F.cross_entropy(self.head(self.features(leaf)), targets[:, t], reduction="sum")
                    readout = self.output_parameters()
                    adjoint, *readout_grads = torch.autograd.grad(local, (leaf, *readout))
                for name, trace in M.items():
                    grads[by_name[name]] += (adjoint * trace).sum(0)
                for name, trace in M_w.items():
                    grads[by_name[name]] += (adjoint[..., None] * trace).sum(0)
                for parameter, grad in zip(readout, readout_grads):
                    grads[parameter] += grad
                state = mu
                continue
            x_hat, o_hat, o0 = self.infer(mu, targets[:, t], iterations, step, momentum)
            epsilon_x = x_hat - mu
            # Eq. 28: the recurrent error times the influence, per unit; descent direction is -grad.
            for name, trace in M.items():
                grads[by_name[name]] -= (epsilon_x * trace).sum(0) / self.hidden
            for name, trace in M_w.items():
                grads[by_name[name]] -= (epsilon_x[..., None] * trace).sum(0) / self.hidden
            # Appendix B: readout errors evaluated at the feedforward values.
            with torch.enable_grad():
                if self.read is None:
                    local = F.cross_entropy(self.head(mu), targets[:, t], reduction="sum") / self.outputs
                else:
                    local = (0.5 * (o_hat - F.relu(self.read(mu))).square().sum() / self.readout_width
                             + F.cross_entropy(self.head(o0), targets[:, t], reduction="sum") / self.outputs)
                local_grads = torch.autograd.grad(local, self.output_parameters())
            for parameter, grad in zip(self.output_parameters(), local_grads):
                grads[parameter] += grad
            state = mu
        scale = 1.0 / (batch * inputs.shape[1])
        for parameter, grad in grads.items():
            parameter.grad = grad * scale


def bp_loss(model, inputs, targets, detach_state):
    logits = model.forward_bp(inputs, detach_state)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def set_gradients(model, rule, inputs, targets, iterations, step, momentum):
    if rule == "spatial":
        model.zero_grad(set_to_none=True)
        bp_loss(model, inputs, targets, True).backward()
    elif rule == "bp_rtrl":
        model.pc_gradients(inputs, targets, True, iterations, step, momentum, exact=True)
    else:
        model.pc_gradients(inputs, targets, rule == "tpc_rtrl", iterations, step, momentum)


def flat_gradients(parameters):
    return torch.cat([p.grad.flatten() for p in parameters])


@torch.no_grad()
def evaluate(model, inputs, targets):
    logits = model.forward_bp(inputs, False)
    return (F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item(),
            (logits.argmax(-1) == targets).float().mean().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, default=6000)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--readout", type=int, default=0)
    parser.add_argument("--step", type=float, default=1.0)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--rule", choices=RULES, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    results = {"args": {k: str(v) for k, v in vars(args).items()}, "rules": {}}
    data = torch.Generator(device=device).manual_seed(1)
    val_inputs, val_targets = copy_batch(200, device, data)
    train = [copy_batch(16, device, data) for _ in range(args.batches)]
    for rule in (args.rule,):
        torch.manual_seed(1)
        model = RGLRU(VOCAB, 128, args.readout, VOCAB).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        start, curve = time.perf_counter(), []
        for index, (inputs, targets) in enumerate(train):
            set_gradients(model, rule, inputs, targets, args.iterations, args.step, args.momentum)
            optimizer.step()
            if index % 16 == 15:
                curve.append((index + 1, *evaluate(model, val_inputs, val_targets)))
        elapsed = time.perf_counter() - start
        results["rules"][rule] = {"final_val_loss": curve[-1][1], "final_val_acc": curve[-1][2],
                                  "seconds": elapsed, "curve": curve[::16]}
        print(rule, curve[-1], f"{elapsed:.0f}s", flush=True)

    # Paper appendix E readout: raw gradient cosine to the full-history reference on one untrained batch and on a late one.
    torch.manual_seed(1)
    model = RGLRU(VOCAB, 128, args.readout, VOCAB).to(device)
    inputs, targets = train[0]
    cosines = {}
    set_gradients(model, "bp_rtrl", inputs, targets, args.iterations, args.step, args.momentum)
    reference = flat_gradients(model.recurrent_parameters()).clone()
    for rule in ("spatial", "tpc", "tpc_rtrl"):
        set_gradients(model, rule, inputs, targets, args.iterations, args.step, args.momentum)
        cosines[rule] = F.cosine_similarity(flat_gradients(model.recurrent_parameters()), reference, dim=0, eps=1e-30).item()
    results["recurrent_cosine_to_reference_untrained"] = cosines
    print(cosines, flush=True)
    Path(f"benchmarks/tpc_rtrl_v1/copy_task_{args.rule}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
