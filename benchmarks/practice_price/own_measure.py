"""Noiseless runs of all 35 selves of saved networks, 8 normal resets each (the same for every file). usage: own_measure.py FILES... -> FILE.npz
pay, net (own net change), all (net change of every coordinate), aim (mean discounted own change) in ranges under random acting; speed (peak joint speed).
For the forecast question, at steps AT of every run: psi (both twins, 18 features: pay, then change x change_scale, discounted at .99, of self w at the action w takes) and
came (what then came, same units, to the episode's end); psi_pay: the same outputs for each want at the states of the pay self."""
import sys, os, numpy as np, torch, gymnasium as gym, importlib.util, multiprocessing as mp
torch.set_num_threads(1); sys.path.insert(0, "."); C, E, AT = 17, 8, np.arange(0, 501, 100); OUT = os.environ.get("OWN", "/var/tmp/infogain/own/")
s = importlib.util.spec_from_file_location("t8", "cleanrl/td7/selves/td7_practice_value_v8.py"); T = importlib.util.module_from_spec(s); sys.modules["t8"] = T; s.loader.exec_module(T)
WANTS = np.concatenate([np.eye(1 + C)[:1], np.eye(1 + C)[1:], -np.eye(1 + C)[1:]]).astype(np.float32)  # pay, + , -
ENVS = []  # one set per worker, reused
def measure(path):
    if os.path.exists(path[:-3] + ".npz"): return path + " kept"
    ENVS.extend(gym.make("HalfCheetah-v4").unwrapped for _ in range(len(WANTS) * E - len(ENVS)))
    sv = torch.load(path, map_location="cpu", weights_only=False); enc, act, cr = T.Encoder(25, 6), T.Actor(25, 6, 1 + C, state_dependent=True), T.TwinCritic(25, 6, 1 + C); enc.load_state_dict(sv["fixed_encoder"]); act.load_state_dict(sv["actor"]); cr.load_state_dict(sv["critic"])
    P = T.HostPolicy(enc, act); P.refresh(); sense, reach, scale = T.make_sense(range(8)), np.load(OUT + "reach.npy"), sv["change_scale"].numpy(); W = np.repeat(WANTS, E, 0); envs = ENVS
    o = np.stack([v.reset(seed=9000 + i % E)[0] for i, v in enumerate(envs)]); X, R, speed = [o], [], np.zeros(len(W))
    def critic(x, w):
        with torch.no_grad(): x, w = torch.from_numpy(x), torch.from_numpy(w); z = enc.zs(x); a = act(x, z, w)[0]; return cr(x, a, enc.zsa(z, a), z, w).numpy()
    psi, psi_pay = [], []
    for t in range(1000):
        x = sense(o)
        if t in AT: psi.append(critic(x, W)); psi_pay.append(critic(np.tile(x[:E], (len(WANTS), 1)), W))
        out = [v.step(a) for v, a in zip(envs, P(x, W)[0])]; o = np.stack([b[0] for b in out]); R.append([b[1] for b in out]); X.append(o); speed = np.maximum(speed, np.abs(o[:, 11:]).max(1))
    X, R = np.array(X), np.array(R); d = np.diff(X, axis=0); F = np.concatenate([R[..., None], d * scale], 2); G, came, aim = np.zeros(F.shape[1:]), {}, 0
    for t in range(999, -1, -1):
        G = F[t] + .99 * G
        if t in AT: came[t] = G
        if t <= 500: aim = aim + G[:, 1:] / scale / 501
    sh = lambda a: a.reshape(len(WANTS), E, *a.shape[1:]); sg, c = np.r_[np.ones(C), -np.ones(C)], np.r_[np.arange(C), np.arange(C)]; net, aim = sh((X[-1] - X[0]) / reach), sh(aim / reach); own = lambda a: np.stack([sg[k] * a[1 + k, :, c[k]] for k in range(2 * C)])
    np.savez(path[:-3] + ".part.npz", pay=sh(R.sum(0)), net=own(net), aim=own(aim), all=net, all_aim=aim, speed=sh(speed), psi=np.stack([sh(p) for p in psi]).astype(np.float32), psi_pay=np.stack([sh(p) for p in psi_pay]).astype(np.float32), came=np.stack([sh(came[t]) for t in AT]).astype(np.float32), at=AT, change_scale=scale)
    os.replace(path[:-3] + ".part.npz", path[:-3] + ".npz"); return path
if __name__ == "__main__":
    with mp.Pool(min(3, len(sys.argv) - 1)) as p:
        for x in p.imap_unordered(measure, sys.argv[1:]): print(x, flush=True)
