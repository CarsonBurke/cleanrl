"""How far across the motor box does what small acts show at a place hold, and how far does a life's learnt body?

If a landing were affine in the act, small variation about today's command would tell the landing of any act (Astra:
error of the contrast s^2 d'G^-1 d, nought once seven independent acts are seen in a sure body).  Contacts and the
posture reached within a turn's five held steps break that.  Here the simulator, as a measuring device only, is set at
PLACES lived places of each life (last 5,000 rows before turn 50,000) and given, from each,
  LOCAL acts m + .1 Z, cut to the box (m the rule's command), and FAR acts uniform in the box.
Readings of the far landings: affine, by least squares on the LOCAL acts of the very place; quadratic is not tried; the
life's learnt body (50,000 rows, saved by how_unsure_of_the_act.py); no change with the act (the local mean).
Told = 1 - squared miss / squared spread of the far landings about their own place's mean, so that only the part due
to the act counts, coordinate by coordinate in units of the life's own changes; by the act's rms distance from m too.
Pay is scored with its known cost of act taken out (speed).  Also: is the slope of the learnt body in the act right?
Guesses fixed before running (lead, 28 Dec), natural lives, change of state: affine tells over .8 of the far spread
(55%); the learnt body over .8 (50%); for speed the learnt body tells more than the local affine one (50%).
None of this is a method: the simulator is set back to a place, which no life can do.  Argument: natural or old.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HOME, SIG, PLACES, LOCAL, FAR = "/var/tmp/oab/lead", .1, 160, 48, 48


def tries(job):
    """Landings (17 readings and speed) of every act from every place, five held steps, by the simulator."""
    import gymnasium as gym

    S, A = job
    env = gym.make("HalfCheetah-v4").unwrapped
    env.reset(seed=0)
    out = np.empty((*A.shape[:2], 18))
    for i, s in enumerate(S.astype(np.float64)):
        q, v = np.concatenate(([0.0], s[:8])), s[8:]
        for j, a in enumerate(A[i].astype(np.float64)):
            env.data.qacc_warmstart[:] = 0
            env.set_state(q, v)
            o, _, _, _, info = env.step(a)
            out[i, j] = np.concatenate((o - s, [info["x_velocity"]]))
    return out


def main():
    import torch
    from torch.func import functional_call, stack_module_state, vmap

    sys.path[:0] = [os.getcwd()]
    from cleanrl.one_life_neural_v5_lives import ActorNet, make_mlp

    dev = torch.device("cuda")
    K = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location=dev, weights_only=False)
    J, rng = len(K["lives"]), np.random.default_rng(1)
    nets, S, om, sd = [], [], [], []
    for n in K["lives"]:
        c = torch.load(f"{HOME}/{n}/ckpt_ep49.pt", map_location=dev, weights_only=False)
        a = ActorNet(17, 6, 128).to(dev)
        a.load_state_dict(c["actor"])
        nets.append(a.net)
        N = int(c["step"])
        rows = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)["S"]
        S.append(rows[N - 5000 + torch.from_numpy(np.sort(rng.choice(5000, PLACES, False)))].float())
        om.append(c["obs_mean"].float())
        sd.append(c["obs_std"].float())
    S, om, sd = torch.stack(S).to(dev), torch.stack(om)[:, None], torch.stack(sd)[:, None]
    norm = lambda s: ((s - om) / sd).clamp(-10, 10)
    call = vmap(lambda p, x: functional_call(nets[0], (p, {}), (x,)))
    oneb = make_mlp(23, (512, 512), 18, zero_last=True).to(dev)
    says = vmap(lambda p, x: functional_call(oneb, (p, {}), (x,)))
    with torch.no_grad():
        m = call(stack_module_state(nets)[0], norm(S)).clamp(-1, 1).cpu().numpy()  # lives, places, 6
    acts = np.concatenate(((m[:, :, None] + SIG * rng.standard_normal((J, PLACES, LOCAL, 6))).clip(-1, 1), rng.uniform(-1, 1, (J, PLACES, FAR, 6))), 2)
    with ProcessPoolExecutor(6) as pool:
        Y = np.stack(list(pool.map(tries, [(S[j].cpu().numpy(), acts[j]) for j in range(J)])))  # lives, places, acts, 18
    with torch.no_grad():
        T = LOCAL + FAR
        x = torch.cat((norm(S)[:, :, None].expand(-1, -1, T, -1), torch.from_numpy(acts).float().to(dev)), 3).flatten(1, 2)
        body = (says(K["body"], x) * K["y1"] + K["y0"]).view(J, PLACES, T, 18).cpu().numpy().astype(float)
    body[..., 17] += .1 * np.square(acts).sum(-1)  # pay to speed
    unit = K["y1"].cpu().numpy()[:, None]  # spread of the life's own changes
    Y, body = Y / unit, body / unit
    X = np.concatenate((np.ones((*acts.shape[:3], 1)), acts - m[:, :, None]), 3)
    A, B = X[:, :, :LOCAL], Y[:, :, :LOCAL]
    fit = np.linalg.pinv(A) @ B  # lives, places, 7, 18
    affine = X @ fit
    flat = np.broadcast_to(B.mean(2, keepdims=True), Y.shape)
    far = slice(LOCAL, None)
    dist = np.sqrt(np.square(acts - m[:, :, None]).mean(-1))[:, :, far]
    own = lambda y: y - y.mean(2, keepdims=True)
    say = lambda x: f"{np.median(x):+.3f} ({np.min(x):+.2f} to {np.max(x):+.2f})"
    print(f"{sys.argv[1]}, {J} lives, {PLACES} places each; told of the far landings' spread about the place's mean; median life (range)")
    spread = np.square(own(Y[:, :, far])).mean((1, 2))
    print("   spread by the act, far over local:", np.round(np.sqrt(np.median(spread / np.square(own(Y[:, :, :LOCAL])).mean((1, 2)), 0)), 1))
    parts = {"change of state": slice(0, 17), "place readings": slice(0, 8), "speeds": slice(8, 17), "speed paid": slice(17, 18)}
    for name, of in parts.items():
        print(f"  {name}")
        for who, y in (("affine", affine), ("learnt", body)):
            miss = np.square(own((y - Y)[:, :, far])).mean((1, 2))
            told = 1 - miss[:, of].mean(1) / spread[:, of].mean(1)
            whole = 1 - np.square((y - Y)[:, :, far][..., of]).mean((1, 2, 3)) / np.square((flat - Y)[:, :, far][..., of]).mean((1, 2, 3))
            near = 1 - np.square(own((y - Y)[:, :, :LOCAL]))[..., of].mean((1, 2, 3)) / np.square(own(Y[:, :, :LOCAL]))[..., of].mean((1, 2, 3))
            print(f"    {who:7s} far {say(told)} | with the place's level {say(whole)} | among local acts {say(near)}")
    edges = np.quantile(dist, (0, .2, .4, .6, .8, 1))
    print("  by rms distance of the act from the command: misses over the far spread, change of state then speed paid")
    for lo, hi in zip(edges[:-1], edges[1:]):
        w = (dist >= lo) & (dist <= hi)
        line = []
        for of in (slice(0, 17), slice(17, 18)):
            base = np.square((flat - Y)[:, :, far][..., of]).mean(-1)[w].mean()
            line += [f"affine {1 - np.square((y - Y)[:, :, far][..., of]).mean(-1)[w].mean() / base:+.3f}" if y is affine else f"learnt {1 - np.square((y - Y)[:, :, far][..., of]).mean(-1)[w].mean() / base:+.3f}" for y in (affine, body)]
        print(f"    {lo:.2f} to {hi:.2f}: " + "  ".join(line))
    worst = 1 - np.square(own((affine - Y)[:, :, far])).mean(2)[..., :17].mean(-1) / np.square(own(Y[:, :, far])).mean(2)[..., :17].mean(-1)
    print("  affine, change of state, told place by place, tenths:", np.round(np.quantile(worst, np.arange(.1, 1, .1)), 2))


if __name__ == "__main__":
    main()
