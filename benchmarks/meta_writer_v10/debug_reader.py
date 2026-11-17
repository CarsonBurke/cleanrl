import sys; sys.path.insert(0, "tests")
import contextlib
import torch
import test_meta_writer_v10 as T
MW, V9 = T.MW, T.V9
args, layout, state, meta, gen = T.build()
with torch.no_grad():
    for p in meta.parameters():
        p.add_(0.02 * torch.randn_like(p))
old = T.reference(meta, args, layout)
P = meta.agent_rule(MW.agent_copies(meta.flat_rule(), T.AGENTS))
def rel(a, b): return ((a - b).norm() / b.norm()).item()
data = T.rollout()
n = T.AGENTS * T.ENVS
tokens = torch.randn(n, T.STEPS, meta.token_features, device="cuda")
ctx = torch.randn(n, args.row_dim, device="cuda")
def run():
    with torch.no_grad():
        z = meta.reader(tokens, ctx, data["segments"], MW.scope(P, "reader."))
        ref = torch.cat([old.reader(tokens[k*T.ENVS:(k+1)*T.ENVS], ctx[k*T.ENVS:(k+1)*T.ENVS], data["agent_segments"][k]) for k in range(T.AGENTS)])
        pop = old.reader(tokens, ctx, data["segments"]) if False else None
        return z, ref
z, ref = run()
print("autocast on : v10 vs v9 rel", rel(z, ref), "maxabs", (z-ref).abs().max().item())
# v9 against itself at another shape: agent 0 alone vs agents 0 with a duplicate packed after it
seg2 = V9.packed_segments(torch.zeros(T.STEPS, 2*T.ENVS, dtype=torch.bool).numpy(), "cuda")
with torch.no_grad():
    a = old.reader(tokens[:T.ENVS], ctx[:T.ENVS], V9.packed_segments(torch.zeros(T.STEPS, T.ENVS, dtype=torch.bool).numpy(), "cuda"))
    b = old.reader(torch.cat((tokens[:T.ENVS], tokens[:T.ENVS])), torch.cat((ctx[:T.ENVS], ctx[:T.ENVS])), seg2)[:T.ENVS]
print("v9 vs v9 (E=4 vs E=8 shapes) rel", rel(b, a), "maxabs", (a-b).abs().max().item())
real = torch.autocast
class Off:
    def __init__(self, *a, **k): self.c = real("cuda", dtype=torch.bfloat16, enabled=False)
    def __enter__(self): return self.c.__enter__()
    def __exit__(self, *a): return self.c.__exit__(*a)
torch.autocast = Off
z, ref = run()
print("autocast off: v10 vs v9 rel", rel(z, ref), "maxabs", (z-ref).abs().max().item())
with torch.no_grad():
    a = old.reader(tokens[:T.ENVS], ctx[:T.ENVS], V9.packed_segments(torch.zeros(T.STEPS, T.ENVS, dtype=torch.bool).numpy(), "cuda"))
    a2 = old.reader(tokens[:T.ENVS], ctx[:T.ENVS], V9.packed_segments(torch.zeros(T.STEPS, T.ENVS, dtype=torch.bool).numpy(), "cuda"))
    b = old.reader(torch.cat((tokens[:T.ENVS], tokens[:T.ENVS])), torch.cat((ctx[:T.ENVS], ctx[:T.ENVS])), seg2)[:T.ENVS]
print("autocast off: v9 vs v9 other shape rel", rel(b, a), "repeat rel", rel(a2, a))
