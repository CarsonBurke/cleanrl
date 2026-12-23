"""Wall time of one utd4 critic segment (1024 updates, 4 target periods) and of the per-rollout refresh."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tests.test_qsd_belief_critic_v1 as T
from cleanrl.shared.runtime import configure_runtime

configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
env = T.make_training_env(T.make_args(), "bench")
for sample in (True, False):
    t = T.make_trainer(env, belief_sample=sample, compile=True)
    for i in range(5):
        torch.cuda.synchronize(); s = time.perf_counter()
        t.train_segment(1024, refresh_policy=True, refresh_norm=False)
        torch.cuda.synchronize(); e = time.perf_counter()
        t._set_basis(); torch.cuda.synchronize(); b = time.perf_counter()
        print(f"sample={sample} segment {i}: {1e3 * (e - s):8.1f} ms  basis {1e3 * (b - e):7.1f} ms  finite={bool(torch.isfinite(t.critic_opt.master).all())}", flush=True)
    print({k: round(float(v), 4) for k, v in t.belief_report().items()})
env.close()
