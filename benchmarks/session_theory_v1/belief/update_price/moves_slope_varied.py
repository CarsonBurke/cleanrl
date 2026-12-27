# moves_slope_matern.py ("raw, held") unchanged, on the lives of keep_lives_varied.py, whose every act has its own independent spread of .1. Only the file of rows, the file of results and the number of
# episodes tested (the 40 after n instead of 20; the first 20 are the old test's own) differ. Does the slope test fail because of the life's design, or the belief's geometry?
# All rows: smooth ones against the slope the output has (derivative; index 1 or under: difference at .05), near and other ones against the difference at .05, on both sides, as in moves_slope_split.py.
# Mark, set beforehand: over all rows of the 40 episodes, in both lives, met fall above nought by 2 se (by episode) and met/foretold in [1/2, 2]. Smooth rows, the first 20 episodes and the last 20 are also told.
# fall = shared - |step|^2, shared = 2 e . step. If the belief is right |step|^2 averages the foretold fall F and shared 2 F: printed are shared / 2F and |step|^2 / F. best scale = shared / (2 |step|^2). +- by episode, linearised.
#   moves_slope_varied.py LIFE N fit          moves_slope_varied.py LIFE N tell [FILE ...]
import sys, torch
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; ROWS = "/var/tmp/oab/leak/varied_lives_50000.pt"; KEPT = "/var/tmp/oab/leak/kept_300000.pt"; MINE = f"/var/tmp/oab/leak/slope_varied_{sys.argv[1]}_{sys.argv[2]}.pt"

def swap(source, *pairs):
    for a, b in pairs: assert source.count(a) == 1, a; source = source.replace(a, b)
    return source

if sys.argv[3] == "fit":
    source = swap(open(FOLDER + "moves_slope_matern.py").read(), ("/slope_matern_", "/slope_varied_"), ("EPISODES, EACH, AFTER = 20,", "EPISODES, EACH, AFTER = 40,"),
                  ('exec(open(FOLDER + "moves_matern.py").read().split("\\nfor k in range(17):")[0], globals())', 'exec(MATERN, globals())'))
    MATERN = swap(open(FOLDER + "moves_matern.py").read().split("\nfor k in range(17):")[0], ('moves_belief.py").read()', f'moves_belief.py").read().replace("{KEPT}", "{ROWS}")'))
    assert open(FOLDER + "moves_belief.py").read().count(KEPT) == 1; sys.argv = sys.argv[:3]; exec(source)
    assert torch.equal(rows, torch.load(ROWS, weights_only=False, mmap=True, map_location="cpu")["rows"][life].double())
else:
    square = lambda z: z.square().sum(-1).sum(-1)
    for file in sys.argv[4:] or [MINE]:
        d = torch.load(file, weights_only=False); a, q, m, smooth = d["size"], d["q"], d["miss"], d["kind"] == 0; pick = lambda x, y: torch.where(smooth[:, None, None], x, y); episode = d["at"] // 1000; ep = episode - episode[0]
        e, c, var = pick(d["J_own"] - d["fine_said"], d["J_wide"] - d["wide_said"]), pick(d["fine_c"], d["wide_c"]), pick(d["fine_var"], d["wide_var"]); step = c * (m / q)[..., None]
        shared, sq, told = 2 * (e * step).sum((1, 2)), square(step), (a * c.square().sum(-1) / q).sum(1); e1, g1 = d["miss1"], d["c1"] / q[..., None]; near = (e1.square() - (e1 - g1 * m[..., None]).square()).mean(-1).sum(1); near_told = (a * d["c1"].square().mean(-1) / q).sum(1)
        print(f"== {file}; index by output {' '.join(f'{v:g}' for v in d['index'].tolist())}; smooth {smooth.double().mean():.2f}, feet near changing {(d['kind'] == 1).double().mean():.2f}, other {(d['kind'] == 2).double().mean():.2f}")
        def ratio(x, y, side):  # sum x / sum y, spread by episode
            r = x[side].sum() / y[side].sum(); z = (x - r * y) / y[side].sum(); one = torch.stack([z[side & (ep == i)].sum() for i in ep[side].unique()]); n = len(one); return r.item(), ((one - one.mean()).square().sum() * n / (n - 1)).sqrt().item()
        for block, where in (("all 40 episodes", ep >= 0), ("first 20", ep < 20), ("last 20", ep >= 20)):
            if not where.any() or (block[0] == "a" and ep.max() < 20): continue
            for kind, part in (("all rows", ep >= 0), ("smooth", smooth), ("near", d["kind"] == 1), ("other", d["kind"] == 2)):
                s = where & part; one = torch.ones_like(told); (x, u), (r, v), (b, bs), (k, ks), (w, ws), (nr, ns) = ratio(shared - sq, one, s), ratio(shared - sq, told, s), ratio(shared, 2 * told, s), ratio(sq, told, s), ratio(shared, 2 * sq, s), ratio(near, near_told, s)
                line = f"   {block}, {kind} ({int(s.sum())}): slope error {square(e)[s].mean():.3g}, met/foretold {square(e)[s].mean() / (a * var.sum(-1)).sum(1)[s].mean():.2f}; fall {x:.3g} +- {u:.2g} ({x / u:.1f} se), foretold {told[s].mean():.3g}, met/foretold {r:.2f} +- {v:.2f}"
                print(line + f"{' PASSES' if x > 2 * u and .5 <= r <= 2 else ' fails'}; shared/2F {b:.2f} +- {bs:.2f}, |step|^2/F {k:.2f} +- {ks:.2f}, best scale {w:.2f} +- {ws:.2f}; one-step miss^2/foretold {m[s].square().sum() / (a * q)[s].sum():.2f}; nearby miss met/foretold {nr:.2f} +- {ns:.2f}")
