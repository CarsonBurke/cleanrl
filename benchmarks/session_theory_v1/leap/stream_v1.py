"""P1 and evidence timing on two recorded TD7 lives (48k steps each): ordinary, and told to practise pitch rate.
State has 18 numbers: z, sin pitch, cos pitch, 6 joints, 9 velocities. Pitch is rebuilt from its rate. CPU, reads files only."""
import numpy as np
DT = 0.05
for tag in ("plain", "roll"):
    a = np.fromfile(f"runs/HalfCheetah-v4__td7_stream_v1_{tag}__1__1798175205/stream.f32", np.float32).reshape(-1, 18+6+18+2).astype(float)
    n = len(a) // 1000; a = a[: n*1000].reshape(n, 1000, -1); s = a[:, :, :18]
    pitch = np.cumsum(s[:, :, 11], 1) * DT
    q = {"z": s[:, :, 0], "pitch": pitch, **{f"joint{j}": s[:, :, 3+j] for j in range(6)}}
    print(tag, "episodes", n, "|rate|>5:", np.mean(abs(s[:, :, 11]) > 5).round(4))
    for k, v in q.items():
        r = [np.sqrt(np.mean((v[-20:, T:] - v[-20:, :-T])**2)) for T in (20, 100, 400, 900)]
        print(f"   {k:7s} rms displacement, last 20 episodes, lag 20,100,400,900: " + " ".join(f"{x:7.2f}" for x in r))
    turns = np.abs(pitch[:, -1]) / 2 / np.pi; ret = a[:, :, 42].sum(1)
    for i in range(0, n, 6): print(f"   ep {i:3d}-{min(n,i+6)-1:3d} |turns| mean {turns[i:i+6].mean():6.2f} max {turns[i:i+6].max():6.2f}  return mean {ret[i:i+6].mean():8.0f}")
