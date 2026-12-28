# True targets for a value of places, a probe and never part of a method: from a place, follow the rule that lived rows 10,000 to 10,999 (as in acts_worth.py) and add up its pay. Varied lives, simulator only.
# Each start is a row's place and one act; its landing is the place whose worth is told, as the pay of the 199 turns after it, discounted from the landing on: just what acts_worth.py's routes ask of V. DRAWS draws of the rule's own noise.
#   lived     rows 0 to 9,999, the act the life took: the life's own landings
#   other     the same rows, one act uniform on the box instead: same places left, other acts
#   reached   375 rows in each of episodes 10 to 49, one uniform act each: where the tested acts lead; fitted only across episodes (value_cover.py)
#   check     200 of the tested landings, to be compared with acts_worth.py's saved returns
#   value_targets.py LIFE [DRAWS]
import sys, math, time, numpy as np, torch, gymnasium as gym, mujoco
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime; configure_runtime()
from cleanrl.shared.hc_lives import Life, _library
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; LEAK = "/var/tmp/oab/leak/"; life = int(sys.argv[1]); DRAWS = int(sys.argv[2]) if len(sys.argv) > 2 else 12; G, H, THREADS, CHUNK = .99, 200, 11, 200; begun = time.time()
log = SummaryWriter(f"runs/HalfCheetah-v4__value_targets_life{life}__1__{int(time.time())}"); kept = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False); rows = torch.load(LEAK + "varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life].double()
source = open(FOLDER + "keep_lives_varied.py").read(); env = dict(np=np, torch=torch, math=math, pay=np.eye(18, dtype=np.float32)[0], logit=math.atanh((math.log(.1) + 5) / 2.5 - 1)); exec(source[source.index("def spread"):source.index("means, pays =")], env); acting = env["spread"](kept["rules"][10][life])
code = open(FOLDER + "acts_worth.py").read(); code = code[code.index("body = gym.make"):code.index("dice = ")]; cut = "PART = max(160 // DRAWS, 1); POOL = P * DRAWS * PART;"; assert code.count(cut) == 1; POOL = CHUNK * DRAWS; exec(code.replace(cut, ""))
dice = np.random.default_rng(1077 + life); late = torch.cat([10000 + 1000 * e + torch.tensor(dice.choice(999, 375, replace=False)).sort().values for e in range(40)]); first = torch.arange(10000); drawn = lambda m: torch.tensor(dice.uniform(-1, 1, (m, 6)))
tested = torch.load(LEAK + f"acts_worth_{life}_24.pt", weights_only=False); some = torch.tensor(dice.choice(1000, 200, replace=False)).sort().values; which = torch.tensor(dice.integers(0, 6, 200))
SETS = dict(check=(tested["at"][some], tested["acts"][some, which]), lived=(first, rows[first, 17:23]), other=(first, drawn(10000)), reached=(late, drawn(15000))); out, done, total = {}, 0, sum(len(a) for a, _ in SETS.values()); weigh = G ** np.arange(H - 1)
for name, (at, act) in SETS.items():
    m = len(at); worth, slow, landing = np.zeros((m, DRAWS)), np.zeros((m, DRAWS)), np.zeros((m, 17)); place = rows[at, :17]
    for a in range(0, m, CHUNK):
        b = min(CHUNK, m - a); wide = lambda q: q[a : a + b].double().repeat_interleave(DRAWS, 0).numpy(); pays, end = follow(wide(place), wide(act), dice.standard_normal((b * DRAWS, H - 1, 6), dtype=np.float32))
        worth[a : a + b], slow[a : a + b], landing[a : a + b] = (pays[:, 1:] @ weigh).reshape(b, DRAWS), pays[:, 150:].mean(1).reshape(b, DRAWS), end.reshape(b, DRAWS, 17)[:, 0]; done += b
        if a % 2000 == 0: log.add_scalar("progress/places_followed", done, done); print(f"   {name} {a + b} of {m}, {done} of {total}; {time.time() - begun:.0f} s", flush=True)
    worth, slow, landing = map(torch.tensor, (worth, slow, landing)); noise, spread = worth.var(1).mean() / DRAWS, worth.mean(1).var(); out[name] = dict(at=at, act=act, landing=landing, worth=worth, late=slow); log.add_scalar(f"target_noise_share/{name}", noise / spread, life)
    print(f"{name}: {m} places, worth {worth.mean():.1f}, spread {spread.sqrt():.1f}; target's noise {noise.sqrt():.1f}, {noise / spread:.3f} of the square of the spread; draws that end going backward {(slow < 0).double().mean():.2f}" + (f"; landings off the rows' by {(landing - rows[at, 23:40]).abs().max():.0e}" if name == "lived" else ""), flush=True)
c, saved = out["check"], (tested["pay"][some, which].double()[..., 1:] * torch.tensor(weigh)).sum(-1); gap = c["worth"].mean(1) - saved.mean(1); se = (c["worth"].var(1) / DRAWS + saved.var(1) / 24).sqrt()
print(f"check against acts_worth.py's saved returns: mean gap {gap.mean():.2f} +- {gap.std() / 200 ** .5:.2f}, gap over its foretold noise, root mean square {(gap.square().mean() / se.square().mean()).sqrt():.2f}; {time.time() - begun:.0f} s"); torch.save(out, LEAK + f"value_targets_{life}.pt"); log.close()
