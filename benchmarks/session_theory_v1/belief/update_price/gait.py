import torch,glob,numpy as np
for d in sorted(glob.glob("/var/tmp/oab/lead/one_life_windows_v3_*_s1_std0.1")+glob.glob("/var/tmp/oab/lead/one_life_windows_v5_*_s1_std0.1")+glob.glob("/var/tmp/oab/lead/one_life_neural_v5_lives_v5_g99_nudge?_s1_std0.1")):
    try: L=torch.load(d+"/life_rows.pt",map_location="cpu",weights_only=False)
    except FileNotFoundError: continue
    S=L["S"][:,1].numpy(); r=np.array(L["ep_returns"]); w=(np.cos(S)<0).reshape(-1,1000).mean(1)  # share of turns on its back
    print(f"{d.split('lives_v5_')[-1].split('one_life_')[-1][:-11]:42s} last10 {r[-10:].mean():6.0f} | share upside down by tenth of life", " ".join(f"{x:.2f}" for x in w.reshape(10,-1).mean(1)))
