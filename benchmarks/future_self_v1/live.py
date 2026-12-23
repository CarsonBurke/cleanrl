"""One HalfCheetah life watched by two learners that share the experience but not the start or the minibatches.
Saves both learners' critics every 1000 updates so foresee.py can ask: can a learner foresee how it will change its mind,
and is that change learning (both learners move alike) or training noise (they do not)?"""
import copy, sys, time
import numpy as np, torch, torch.nn.functional as F
from cleanrl.shared.mujoco_env import make_mujoco_vector_env

OUT = sys.argv[1]
UPDATES, EVERY, ENVS, PER_STEP, BATCH, WARM = 100_000, 1000, 16, 8, 256, 640
GAMMA, TAU, LR = .99, .005, 3e-4
torch.manual_seed(1); np.random.seed(1); torch.set_float32_matmul_precision("high")
dev = torch.device("cuda")


def layers(n, sizes):
    """n independent networks stored as one batch."""
    out = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        out += [(torch.rand(n, i, o, device=dev) * 2 - 1) / i ** .5, torch.zeros(n, 1, o, device=dev)]
    return [p.requires_grad_() for p in out]


def forward(p, x):
    for i in range(0, len(p), 2):
        x = torch.baddbmm(p[i + 1], x, p[i])
        if i < len(p) - 2: x = F.relu(x)
    return x


def main():
    env = make_mujoco_vector_env("HalfCheetah-v4", ENVS, num_threads=2)
    obs, _ = env.reset(seed=[1 + i for i in range(ENVS)]); O, A = obs.shape[1], 6
    # critics 0,1 belong to learner A and 2,3 to learner B; only A's critics steer the shared body
    q, pi = layers(4, [O + A, 256, 256, 1]), layers(1, [O, 256, 256, A])
    tq, tpi = [p.detach().clone() for p in q], [p.detach().clone() for p in pi]
    oq = torch.optim.Adam(q, LR, fused=True, capturable=True); op = torch.optim.Adam(pi, LR, fused=True, capturable=True)
    n = WARM + UPDATES // PER_STEP + 1
    S, S2 = (torch.zeros(n * ENVS, O, device=dev) for _ in range(2)); U = torch.zeros(n * ENVS, A, device=dev); R = torch.zeros(n * ENVS, device=dev)

    @torch.compile
    def critic_loss(s, a, r, s2, eps):
        with torch.no_grad():
            a2 = (torch.tanh(forward(tpi, s2.reshape(1, -1, O))).view(2, BATCH, A) + eps).clamp(-1, 1)
            y = forward(tq, torch.cat([s2, a2], -1).repeat_interleave(2, 0)).view(2, 2, BATCH).amin(1)
            y = (r + GAMMA * y).repeat_interleave(2, 0)
        return F.mse_loss(forward(q, torch.cat([s, a], -1).repeat_interleave(2, 0)).squeeze(-1), y) * 4

    @torch.compile
    def actor_loss(s):
        return -forward([p[:1].detach() for p in q], torch.cat([s, torch.tanh(forward(pi, s))], -1)).mean()

    size = 0; ret = np.zeros(ENVS); snaps, scores, done_updates, t0 = [], [], 0, time.time()
    for t in range(n):
        s = torch.as_tensor(obs, dtype=torch.float32, device=dev)
        if t < WARM: a = torch.rand(ENVS, A, device=dev) * 2 - 1
        else:
            with torch.no_grad(): a = (torch.tanh(forward(pi, s[None]))[0] + .1 * torch.randn(ENVS, A, device=dev)).clamp(-1, 1)
        nxt, rew, term, trunc, _ = env.step(a.cpu().numpy()); ret += rew
        if trunc.any():                      # all bodies reset together; that one step is not stored
            scores.append((done_updates, float(ret.mean()))); ret[:] = 0
        else:
            j = slice(size, size + ENVS); S[j] = s; U[j] = a; R[j] = torch.as_tensor(rew, dtype=torch.float32, device=dev)
            S2[j] = torch.as_tensor(nxt, dtype=torch.float32, device=dev); size += ENVS
        obs = nxt.copy()
        if t < WARM: continue
        for _ in range(PER_STEP):
            i = torch.randint(size, (2, BATCH), device=dev); eps = (.2 * torch.randn(2, BATCH, A, device=dev)).clamp(-.5, .5)
            oq.zero_grad(); critic_loss(S[i], U[i], R[i], S2[i], eps).backward(); oq.step(); done_updates += 1
            if done_updates % 2 == 0:
                op.zero_grad(); actor_loss(S[i[:1]]).backward(); op.step()
                with torch.no_grad(): torch._foreach_lerp_(tq, q, TAU); torch._foreach_lerp_(tpi, pi, TAU)
            if done_updates % EVERY == 0: snaps.append(([p.detach().half().cpu() for p in q], size))
            if done_updates % 10_000 == 0: print(done_updates, f"{time.time()-t0:.0f}s score {scores[-1][1]:.0f}", flush=True)
            if done_updates >= UPDATES: break
        if done_updates >= UPDATES: break
    torch.save(dict(critics=[torch.stack([s[0][k] for s in snaps]) for k in range(len(q))], sizes=[s[1] for s in snaps],
                    S=S[:size].cpu(), U=U[:size].cpu(), scores=scores), OUT)


main()
