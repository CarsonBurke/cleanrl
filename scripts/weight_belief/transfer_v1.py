"""Does learning to preserve other evidence help a never-short-delay source?"""
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from scripts.weight_belief.recursive_v1 import evaluate, fit, train


def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path("runs") / f"Toy__weight_belief_transfer_v1__1__{int(time.time())}"
    fits = fit(torch.Generator(device="cuda").manual_seed(1))
    report = {}
    with SummaryWriter(str(folder)) as log:
        for mode in ("long", "transfer"):
            for initial in (.8, .94, .995):
                name = f"{mode}_{initial}"
                rule = train(mode, fits, log, retention=initial)
                retention, _, _, reversed_weight, *_ = rule
                result = evaluate(rule, mode, fits, 128)
                response = reversed_weight * retention**128
                # Conditional expected payoff gain from buying vs skipping.
                gain = -1.6 * response - response.square()
                result.update(reversed_response=response.item(), reversed_gain=gain.item())
                report[name] = result
                log.add_scalar(f"{name}/gain", gain, 800)
                print(name, "retention, input, effective response, gross gain",
                      *(round(float(x), 7) for x in (retention, reversed_weight, response, gain)), flush=True)
    (folder / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
