"""K=8 EnsembleCritic train-step layouts (fwd+bwd at the critic batch): v7 forward vs a
shared-input fused-GEMM forward. Timing only."""
import torch
import torch.nn.functional as F
from types import SimpleNamespace
import numpy as np, gymnasium as gym, tyro
import cleanrl.ppo_continuous_action_qsd_bayes_trust_v7 as v7
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import avg_l1_norm

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
args = v7.validate_args(tyro.cli(v7.Args, args=["--target", "ens_pess"]))
envs = SimpleNamespace(single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
                       single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64))
agent = v7.EnsembleAgent(envs, args).cuda()
critic = agent.critic
critic.td_ms.fill_(1.0)

def fused(self, state, action, zsa, zs):
    k, h = self.heads, self.w2.shape[-1]
    s_in = torch.cat((state, action), -1)
    x0 = F.linear(s_in, self.w0.reshape(k * h, -1), self.b0.reshape(-1)).view(-1, k, h).transpose(0, 1)
    x = avg_l1_norm(x0)
    emb = torch.cat((zsa, zs), -1)
    shared = F.linear(emb, self.w1[..., h:].reshape(k * h, -1), self.b1.reshape(-1)).view(-1, k, h).transpose(0, 1)
    x1 = F.elu(torch.baddbmm(shared, x, self.w1[..., :h].mT))
    x2 = F.elu(torch.baddbmm(self.b2[:, None], x1, self.w2.mT))
    q = torch.baddbmm(self.b3[:, None, None], x2, self.w3[:, :, None]).squeeze(-1)
    q = q + (self.prior_coef * self.td_ms.sqrt()) * self.prior(state, action, k)
    return q.mT.contiguous()

def bench(label, fn, reps=200):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps): fn()
    e.record(); torch.cuda.synchronize()
    print(f"{label:50s} {s.elapsed_time(e) / reps * 1e3:8.1f} us", flush=True)

for R in (256, 512):
    st, ac = torch.randn(R, 17, device="cuda"), torch.rand(R, 6, device="cuda") * 2 - 1
    zsa, zs = torch.randn(R, 256, device="cuda"), torch.randn(R, 256, device="cuda")
    with torch.no_grad():
        ref = critic(st, ac, zsa, zs); alt = fused(critic, st, ac, zsa, zs)
    print("max rel diff", float((ref - alt).abs().max() / ref.abs().max()))
    def step(f):
        q = f(st, ac, zsa, zs); q.square().mean().backward()
    for name, f in (("v7 forward", lambda *a: critic(*a)), ("fused shared-input", lambda *a: fused(critic, *a))):
        bench(f"eager fwd+bwd R={R} {name}", lambda: step(f))
        with torch.no_grad():
            bench(f"eager fwd    R={R} {name}", lambda: f(st, ac, zsa, zs))
    cf = torch.compile(lambda *a: critic(*a), fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    cg = torch.compile(lambda *a: fused(critic, *a), fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    bench(f"compiled fwd+bwd R={R} v7", lambda: step(cf))
    bench(f"compiled fwd+bwd R={R} fused", lambda: step(cg))
