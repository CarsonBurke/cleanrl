"""What would a life on its back risk by learning to run upright, and what could it win?  Saved lives only; learning curves of lives that ended upright stand in for practice."""
import glob, numpy as np, torch
R = "/var/tmp/oab/lead/"; back, up = [], []
for d in glob.glob(R + "one_life_windows_v[35]_*_s1_std0.1") + glob.glob(R + "one_life_neural_v5_lives_v5_g99_nudge?_s1_std0.1"):
    L = torch.load(d + "/life_rows.pt", map_location="cpu", weights_only=False); r = np.array(L["ep_returns"][:100]); b = (np.cos(L["S"][:, 1].numpy()) < 0).reshape(-1, 1000).mean(1)
    if b[10:].mean() > .9: back.append(r)
    elif b[-10:].mean() < .5: up.append(r)
back, up = np.array(back), np.array(up); c = back.mean(0)
print(f"{len(back)} lives on the back, {len(up)} upright at the end")
for at in (10, 20, 40, 60, 80):  # switch at episode `at`, practise from nothing, as the upright lives did from birth
    left = 100 - at; gain = up[:, :left] - c[at:]; whole = gain.sum(1); low = np.minimum(np.cumsum(gain, 1).min(1), 0)
    # give up where the running total is worst: the most one can lose if upright never pays
    print(f"switch at {at:2d}: staying earns {c[at:].mean():5.0f} an episode | total won or lost over the {left} left: median {np.median(whole):+8.0f}, worst {whole.min():+8.0f}, lives that win {np.mean(whole > 0):.2f} | deepest loss on the way: median {np.median(low):+7.0f}, worst {low.min():+7.0f} | break-even chance {-np.median(low) / (np.median(whole) - np.median(low)) if np.median(whole) > 0 else float('nan'):.3f}")
