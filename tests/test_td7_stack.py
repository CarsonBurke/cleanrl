"""The stacked learner against the single trainers it replaces: same weights, rows and random numbers in, same learner out, arm by arm."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import cleanrl.shared.td7_stack as stack
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import NETS, LearnerArm, StackedTD7
from cleanrl.td7.one_rule import least_price
from cleanrl.td7.one_rule import td7_one_rule_v3 as one_rule
from cleanrl.td7.selves import td7_practice_control_v2 as control
from cleanrl.td7.selves import td7_practice_value_v11 as value

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
FORK = Path("/var/tmp/infogain/own/fork.pt")  # a lived v8 learner at 100k steps: real weights, moments, rows and priorities
SMALL = 5000


class Log:
    def add_scalar(self, *a):
        pass


@pytest.fixture(params=["fp32", "tf32"])
def precision(request):
    yield request.param
    configure_runtime()


def set_precision(name):
    if name == "fp32":
        configure_runtime(matmul_precision="highest", allow_tf32=False)
    else:
        configure_runtime()


def state(seed):
    """A learner's state in the single trainer's format, from the fork if there is one."""
    if FORK.exists():
        saved = torch.load(FORK, map_location="cpu", weights_only=False)
        saved["storage"], saved["priority"] = saved["storage"][: SMALL * 4], saved["priority"][: SMALL * 4]
    else:
        torch.manual_seed(0)
        nets = {}
        for net in NETS:
            make = value.Encoder(25, 6) if "encoder" in net else value.TwinCritic(25, 6, 18) if "critic" in net else value.Actor(25, 6, 18, state_dependent=True)
            nets[net] = make.state_dict()
        moments = []
        for net in stack.OPTIMIZED:
            for x in nets[net].values():
                moments += [1e-3 * torch.randn_like(x), 1e-5 * torch.rand_like(x), torch.tensor(1000.0)]
        moments += [torch.tensor(0.1), torch.tensor(0.1), torch.tensor(1000.0)]
        scalars = dict(log_alpha=torch.tensor(-2.0), max_priority=torch.tensor(2.0), running_max=torch.tensor(50.0), running_min=torch.tensor(-50.0),
                       max_target=torch.tensor(40.0), min_target=torch.tensor(-40.0), change_scale=torch.rand(17), allocation=torch.rand(34).cumsum(0))
        saved = dict(nets=nets, moments=moments, scalars=scalars, storage=torch.randn(SMALL, 75), priority=1 + torch.rand(SMALL), steps=2000)
        saved["moments"][2::3] = [torch.tensor(2000.0 if 30 <= i < 78 else 1000.0) for i in range(2, len(moments), 3)]
        saved["storage"][:, -1] = 1
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(saved["storage"]), generator=generator)
    saved["storage"], saved["priority"] = saved["storage"][order], saved["priority"][order]
    saved["storage"][::50, -1] = 0  # some broken rows
    saved["steps"] -= saved["steps"] % 250
    count = iter(saved["moments"][2::3])
    for net, times in (("actor", 2), ("critic", 1), ("encoder", 1)):
        for _ in saved["nets"][net]:
            next(count).fill_(saved["steps"] // times)
    next(count).fill_(saved["steps"] // 2)
    if seed > 1:  # arms that share no weight
        for net in NETS:
            saved["nets"][net] = {name: x * (1 + 0.01 * torch.randn(x.shape, generator=generator).to(x)) for name, x in saved["nets"][net].items()}
    return saved


class Fed:
    """Feeds the single trainer's captured step from buffers instead of the CUDA generator."""

    def __init__(self):
        self.u, self.u3 = torch.zeros(256, device="cuda"), torch.zeros(3, 3, 256, device="cuda")
        self.noise = [torch.zeros(256, 6, device="cuda") for _ in range(2)]
        self.wants = self.normals = 0
        self.rand, self.randn = torch.rand, torch.randn

    def __enter__(self):
        def rand(*shape, **kw):
            if shape == (256,):
                self.wants = self.normals = 0
                return self.u
            if shape in ((3, 256), (2, 256)):  # with one goal there is no row to draw
                self.wants += 1
                return self.u3[self.wants - 1][: shape[0]]
            return self.rand(*shape, **kw)

        def randn(*shape, **kw):
            if shape == (256, 6):
                self.normals += 1
                return self.noise[self.normals - 1]
            return self.randn(*shape, **kw)

        torch.rand, torch.randn = rand, randn
        return self

    def __exit__(self, *a):
        torch.rand, torch.randn = self.rand, self.randn


OPTIMIZERS = ("actor_optimizer", "critic_optimizer", "encoder_optimizer", "alpha_optimizer")


class Single:
    """One single trainer, loaded with a state and fed given random numbers."""

    def __init__(self, module, saved, compile=True, **options):
        with Fed() as self.fed:
            args = module.Args(compile=compile, buffer_size=len(saved["storage"]) + 10, **options)
            self.g = g = module.TD7Agent(25, 6, 17, 1000, args, torch.device("cuda"), Log())
        with torch.no_grad():
            for net in NETS:
                getattr(g, net).load_state_dict(saved["nets"][net])
            for mine, theirs in zip(self.moments(), saved["moments"], strict=True):
                mine.copy_(theirs)
            for name, x in saved["scalars"].items():
                if hasattr(g, name):  # td7_one_rule_v3 has a goal instead of an allocation
                    getattr(g, name).copy_(x)
            n = len(saved["storage"])
            g.storage[:n], g.priority[:n] = saved["storage"].cuda(), saved["priority"].cuda()
            g.last.fill_(n - 1)
            g.training_steps = saved["steps"]
        self.n = n

    @classmethod
    def new(cls, module, seed, rows, **options):
        """A trainer at birth: nothing lived, nothing learnt."""
        self = cls.__new__(cls)
        torch.manual_seed(seed)
        with Fed() as self.fed:
            self.g = module.TD7Agent(25, 6, 17, 1000, module.Args(buffer_size=rows, **options), torch.device("cuda"), Log())
        self.n = 0
        return self

    def moments(self):
        return [x for name in OPTIMIZERS for group in getattr(self.g, name).param_groups for p in group["params"]
                for _, x in sorted(getattr(self.g, name).state[p].items())]

    def update(self, numbers):
        self.fed.u.copy_(numbers["u"]), self.fed.u3.copy_(numbers["u3"])
        self.fed.noise[0].copy_(numbers["noise"]), self.fed.noise[1].copy_(numbers["eps"])
        self.g.train()

    def dump(self):
        g = self.g
        return dict(nets={net: {k: v.detach().clone() for k, v in getattr(g, net).state_dict().items()} for net in NETS}, moments=[x.clone() for x in self.moments()],
                    scalars={name: getattr(g, name).detach().clone() for name in StackedTD7.SCALARS}, priority=g.priority[: self.n].cpu(), steps=g.training_steps)


def numbers(seed, updates):
    g = torch.Generator("cuda").manual_seed(seed)
    draw = lambda f, *shape: f(updates, *shape, device="cuda", generator=g)
    return dict(u=draw(torch.rand, 256), u3=draw(torch.rand, 3, 3, 256), noise=draw(torch.randn, 256, 6), eps=draw(torch.randn, 256, 6))


def centred(one, seed):
    """Uniforms that fall on the middles of 256 different rows: at a row's edge the single trainer's float32 running sum may round to the next row."""
    priority = one.g.priority[: one.n].double()
    rows = torch.multinomial(priority, 256, generator=torch.Generator("cuda").manual_seed(seed))
    total = priority.cumsum(0)
    return ((total[rows] - priority[rows] / 2) / total[-1]).float()


class FedStack(StackedTD7):
    """Slot i of a burst gets given numbers i of every arm (all arms start a burst at an even count here)."""

    def feed(self, given):
        self.given, self.used = given, 0

    def _draw(self, active):
        u3 = torch.zeros(self.K, stack.CHUNK, 3, 3, 256, device="cuda")
        for k in active:
            for name, into in (("u", self.S["u"]), ("noise", self.S["noise"]), ("eps", self.S["eps"]), ("u3", u3)):
                x = self.given[k][name][self.used : self.used + stack.CHUNK]
                into[k, : len(x)] = x
        self.S["wants"].copy_(self.draw_wants(u3))
        self.used += stack.CHUNK


ARMS = [LearnerArm(seed=1), LearnerArm(seed=2, play=True, mean_target=True, target_update_rate=50, encoder_update_rate=250), LearnerArm(seed=3, play=True, become=False)]
SINGLES = [(control, dict(play=False)), (value, dict(play=True)), (control, dict(play=True, become=False))]


def stacked(arms, states, cls=FedStack):
    g = cls(arms, [s["nets"] for s in states], 25, 6, 18, len(states[0]["storage"]) + 10, 1000)
    for k, saved in enumerate(states):
        g.load(k, saved)
    return g


def differences(a, b, lr=3e-4):
    """How far two learners are apart: weights in units of one Adam step, moments and scalars relative to their size."""
    out = {}
    for net in ("actor", "critic", "encoder", "actor_target", "critic_target", "fixed_encoder", "fixed_encoder_target"):
        d = torch.cat([(a["nets"][net][k].cuda() - b["nets"][net][k].cuda()).abs().flatten() for k in b["nets"][net]])
        out[net + "/step"] = d.square().mean().sqrt().item() / lr
    m = [(x.cuda().float(), y.cuda().float()) for x, y in zip(a["moments"], b["moments"], strict=True)]
    for i, name in enumerate(("m", "v", "count")):
        out["moments/" + name] = max(((x - y).norm() / y.norm().clamp(min=1e-20)).item() for x, y in m[i::3])
    for name in StackedTD7.SCALARS:
        x, y = a["scalars"][name].cuda(), b["scalars"][name].cuda()
        out[name] = ((x - y).norm() / y.norm().clamp(min=1e-12)).item()
    out["priority"] = ((a["priority"] - b["priority"]).abs() > 1e-3 * b["priority"]).float().sum().item()  # rows
    return out


@pytest.mark.parametrize("updates", [1, 2])
def test_update_matches_the_single_trainer(precision, updates):
    set_precision(precision)
    states = [state(arm.seed) for arm in ARMS]
    given = [numbers(10 + k, updates) for k in range(3)]
    g = stacked(ARMS, states)
    singles = [[Single(module, states[k], compile=c, **options) for c in (True, False)] for k, (module, options) in enumerate(SINGLES)]
    for i in range(updates):
        for k in range(3):
            given[k]["u"][i] = centred(singles[k][0], seed=100 * i + k)
        g.feed(given)
        g.train([1] * 3)  # the second one takes slot 1, so numbers 1
        for k in range(3):
            for one in singles[k]:
                one.update({name: x[i] for name, x in given[k].items()})
    dumps = [(g.dump(k), compiled.dump(), eager.dump()) for k, (compiled, eager) in enumerate(singles)]
    if precision == "tf32":  # TF32 rounds its inputs to 10 bits: the yardstick is how far that puts the single trainer from itself in fp32
        set_precision("fp32")
        for k, (module, options) in enumerate(SINGLES):
            one = Single(module, states[k], **options)
            for i in range(updates):
                one.update({name: x[i] for name, x in given[k].items()})
            dumps[k] = *dumps[k][:2], one.dump()
    report = {}
    for k, (mine, theirs, plain) in enumerate(dumps):
        apart, scale = differences(mine, theirs), differences(plain, theirs)
        report[k] = {name: (f"{x:.1e}", f"{scale[name]:.1e}") for name, x in apart.items()}
        print(precision, updates, "arm", k, "(stacked - single, single " + ("eager" if precision == "fp32" else "in fp32") + " - single)", json.dumps(report[k]))
        assert mine["steps"] == theirs["steps"]
        moved = differences(theirs, states[k])
        for name in ("actor", "critic", "encoder"):
            if name != "actor" or updates == 2:
                assert moved[name + "/step"] > 0.05  # the update did something
            assert apart[name + "/step"] <= (1e-4 if precision == "fp32" else 3 * scale[name + "/step"]), (k, name, apart, scale)
        for name in ("actor_target/step", "critic_target/step", "fixed_encoder/step", "fixed_encoder_target/step", "moments/count", "change_scale"):
            assert apart[name] == 0, name
        for name in ("moments/m", "moments/v", *StackedTD7.SCALARS):
            assert apart[name] <= (1e-4 if precision == "fp32" else 3 * scale[name] + 1e-5), (k, name, apart[name], scale[name])
        assert apart["priority"] <= (0 if precision == "fp32" else 1.5 * scale["priority"])


def test_many_updates_and_every_kind_of_copy():
    """50 updates in fp32 stay within 1% of the way travelled (a copy of the targets included, in arm 1). Later on rounding decides which rows are
    drawn and which self a next state continues as, and the single trainer parts from itself just the same (benchmarks/td7_fast/agree.py); what
    must still hold after 250 updates, when every arm copies everything, is that the copies are copies and the counts agree."""
    set_precision("fp32")
    states = [state(arm.seed) for arm in ARMS]
    given = [numbers(20 + k, 250) for k in range(3)]
    g = stacked(ARMS, states)
    singles = [Single(module, states[k], **options) for k, (module, options) in enumerate(SINGLES)]
    for i in range(250):
        for k, one in enumerate(singles):
            given[k]["u"][i] = centred(one, seed=1000 * i + k)
            one.update({name: x[i] for name, x in given[k].items()})
        g.feed([{name: x[i : i + 1].expand(2, *x.shape[1:]) for name, x in numbers_k.items()} for numbers_k in given])
        g.train([1] * 3)
        if i + 1 == 50:
            for k, one in enumerate(singles):
                apart, moved = differences(g.dump(k), one.dump()), differences(one.dump(), states[k])
                print("50 updates, arm", k, {name: (f"{x:.1e}", f"{moved[name]:.1e}") for name, x in apart.items()})
                for name in ("actor", "critic", "encoder", "critic_target", "fixed_encoder_target"):
                    assert apart[name + "/step"] <= 0.01 * moved[name + "/step"], (k, name)
                assert k != 1 or moved["critic_target/step"] > 1
    for k, one in enumerate(singles):
        mine, theirs = g.dump(k), one.dump()
        for a in (mine, theirs):
            for target, source in (("actor_target", "actor"), ("critic_target", "critic"), ("fixed_encoder", "encoder")):
                assert all(torch.equal(a["nets"][target][name], a["nets"][source][name]) for name in a["nets"][source])
        apart = differences(mine, theirs)
        assert mine["steps"] == theirs["steps"] and apart["moments/count"] == 0 and apart["fixed_encoder_target/step"] == 0


def test_a_life_as_the_trainers_live_it():
    """New learners, episodes uploaded between bursts, more rows than one top node of the tree holds, and the weights exported to act: as the single
    trainers do it. Uniforms fall on the middles of rows; elsewhere the single trainer's running sum draws a neighbour now and then, and compiled
    and eager it then parts from itself by a tenth of the distance moved within ten updates."""
    set_precision("fp32")
    lived = torch.load(FORK, map_location="cpu", weights_only=False)["storage"] if FORK.exists() else torch.cat([state(1)["storage"]] * 9)
    singles = [Single.new(module, k, 44000, **options) for k, (module, options) in enumerate(SINGLES)]
    s = FedStack(ARMS, [{net: getattr(one.g, net).state_dict() for net in NETS} for one in singles], 25, 6, 18, 44000, 1000)
    start = [{net: torch.cat([x.flatten() for x in getattr(one.g, net).state_dict().values()]) for net in NETS} for one in singles]

    def upload(first, count):
        for k, one in enumerate(singles):
            one.g.staging_np[:count] = s.staging_np[k, :count] = lived[first : first + count].numpy()
            one.g.staged = count
            one.g.flush()
            one.n = one.g.size
        s.append([count] * 3)

    done = 0
    for episode in range(43):
        upload(1000 * episode, 617 if episode == 41 else 1000)
        updates = {0: 30, 40: 230, 41: 60}.get(episode, 0)
        given = [numbers(1000 + 10 * episode + k, max(updates, 1)) for k in range(3)]
        for i in range(updates):
            done += 1
            for k, one in enumerate(singles):
                given[k]["u"][i] = centred(one, seed=1000 * done + k)
            s.feed([{name: x[i].expand(stack.CHUNK, *x[i].shape) for name, x in g.items()} for g in given])
            s.train([1] * 3)
            for k, one in enumerate(singles):
                one.update({name: x[i] for name, x in given[k].items()})
    assert s.leaf.shape[1] > 32768 and min(s.size) > 32768 and done == 320
    s.refresh_policy()
    for k, one in enumerate(singles):
        g, n = one.g, one.g.size
        assert s.size[k] == n and torch.equal(s.rows[k, :n], g.storage[:n])
        assert torch.equal(s.S["change_scale"][k], g.change_scale)
        gap = (s.leaf[k, :n] / g.priority[:n] - 1).abs()
        print(f"arm {k}: priorities off by {gap.max():.1e} at most, {gap.mean():.1e} on average")
        assert gap.mean() < 1e-3
        for net in NETS:
            mine, theirs = (torch.cat([x.flatten() for x in d.values()]) for d in (s.state_dict(net, k), getattr(g, net).state_dict()))
            moved = ((mine - theirs).norm() / (theirs - start[k][net]).norm().clamp(min=1e-9)).item()  # a target may not have moved yet
            print(f"arm {k}: {net} apart by {moved:.1e} of the distance moved")
            assert moved < 0.01
        g.policy.refresh()
        theirs = np.concatenate([view.ravel() for view in g.policy._views])
        assert theirs.size == s.policy_np[k].size
        exported = torch.cat([x.flatten() for x in [*g.fixed_encoder.state_dict().values()][:6] + [*g.actor.state_dict().values()]]).cpu().numpy()
        np.testing.assert_array_equal(np.sort(exported), np.sort(theirs))
        assert np.linalg.norm(theirs - s.policy_np[k]) < 1e-3 * np.linalg.norm(theirs)


def test_one_goal_at_a_time(precision):
    """The learner of td7_one_rule_v3: every arm its own goal, changed between bursts, among them pay itself."""
    set_precision(precision)
    arm = dict(play=True, mean_target=True, target_update_rate=50, encoder_update_rate=250)
    arms, states = [LearnerArm(seed=k, **arm) for k in (1, 2, 3)], [state(k) for k in (1, 2, 3)]
    wants, names = least_price.skills(17)
    bursts = [(2, ("+1", "pay", "-0")), (22, ("-16", "+3", "pay")), (26, ("pay", "+3", "+0"))]
    singles = [[Single(one_rule, states[k], compile=c) for c in (True, False)] for k in range(3)]
    g, done = stacked(arms, states), 0
    for burst, (updates, goals) in enumerate(bursts):
        for k, goal in enumerate(goals):
            want = wants[names.index(goal)]
            g.set_goal(k, want)
            for one in singles[k]:
                one.g.practise(want)
        for _ in range(updates):
            given = [numbers(500 + 10 * done + k, 1) for k in range(3)]
            for k in range(3):
                given[k]["u"][0] = centred(singles[k][0], seed=7000 + 10 * done + k)
            drawn = g.draw_wants(torch.stack([x["u3"][0] for x in given])[:, None])
            for k in range(3):
                goal = singles[k][0].g.goal
                shares = [(drawn[k][..., 0] == 1).float().mean().item(), (drawn[k] == goal).all(-1).float().mean().item()]
                assert shares == [1, 1] if goal[0] == 1 else abs(shares[0] - 0.5) < 0.1 and abs(shares[1] - 0.25) < 0.1, (k, goals[k], shares)
            g.feed([{name: x[0].expand(stack.CHUNK, *x[0].shape) for name, x in one.items()} for one in given])
            g.train([1] * 3)
            for k in range(3):
                for one in singles[k]:
                    one.update({name: x[0] for name, x in given[k].items()})
            done += 1
        for k in range(3):
            reference, eager = singles[k][0].dump(), singles[k][1].dump()
            ours, theirs = differences(g.dump(k), reference), differences(eager, reference)
            if precision == "fp32":
                worst = {name: (x, theirs[name]) for name, x in ours.items() if name.endswith("/step") or name.startswith("moments")}
                print(f"after {done} arm {k} ({goals[k]}): stack | old eager", {name: f"{x:.0e} | {y:.0e}" for name, (x, y) in worst.items()})
                limit = 1e-3 if done == 2 else 0.05
                assert max(x for x, _ in worst.values()) < limit, worst
            elif done == 2:
                assert ours["moments/m"] < 0.03, ours


def same(a, b):
    flat = lambda d: [*(x for net in NETS for x in d["nets"][net].values()), *d["moments"], *d["scalars"].values(), d["storage"], d["priority"]]
    return a["steps"] == b["steps"] and all(torch.equal(x.cpu(), y.cpu()) for x, y in zip(flat(a), flat(b), strict=True))


def test_an_arm_does_not_depend_on_its_neighbours():
    """Bit for bit: other neighbours, learning other amounts, from other parities, or stopped."""
    configure_runtime()
    states = [state(s) for s in (1, 2, 3)]
    other = LearnerArm(seed=9, play=True, mean_target=True, target_update_rate=50)
    a = stacked([ARMS[0], ARMS[1], ARMS[2]], states, StackedTD7)
    b = stacked([ARMS[0], other, other], [states[0], states[2], states[1]], StackedTD7)
    for ours, first, second in ((301, (301, 301), (0, 1250)), (250, (250, 250), (333, 0)), (7, (7, 0), (0, 7))):
        a.train([ours, *first])
        b.train([ours, *second])
        assert same(a.dump(0), b.dump(0))
    before = b.dump(2)
    b.train([4, 4, 0])
    assert same(before, b.dump(2))


def test_dump_and_load_are_inverse_and_training_goes_on_the_same():
    configure_runtime()
    states = [state(s) for s in (1, 2)]
    a = stacked(ARMS[:2], states, StackedTD7)
    a.train([101, 100])
    saved = [copy.deepcopy(a.dump(k)) for k in range(2)]
    b = stacked(ARMS[:2], states, StackedTD7)
    for k in range(2):
        b.load(k, saved[k])
        assert same(saved[k], b.dump(k))
    a.train([99, 150])
    b.train([99, 150])
    assert all(same(a.dump(k), b.dump(k)) for k in range(2))


def test_what_was_learnt_can_be_put_back_without_the_replay():
    """As between episodes: weights, moments and counts go back, rows and priorities lived since then stay."""
    configure_runtime()
    g = stacked(ARMS[:2], [state(1), state(2)], StackedTD7)
    g.train([100, 100])
    saved = copy.deepcopy(g.dump(0, replay=False))
    assert len(saved["storage"]) == 0
    g.train([60, 60])
    before, beside = copy.deepcopy(g.dump(0)), copy.deepcopy(g.dump(1))
    g.load(0, saved, replay=False)
    after = g.dump(0)
    assert torch.equal(after["storage"], before["storage"]) and torch.equal(after["priority"], before["priority"])
    assert same({**after, "storage": saved["storage"], "priority": saved["priority"]}, saved)
    assert same(g.dump(1), beside)


def test_a_table_of_wants_is_drawn_by_its_shares():
    configure_runtime()
    arms = [LearnerArm(seed=1), LearnerArm(seed=2, play=True, practise=1.0, bare=1.0)]
    g = StackedTD7(arms, [state(1)["nets"], state(2)["nets"]], 25, 6, 18, 1000, 1000, table_rows=40)
    table = np.linalg.norm(np.ones((40, 18)), axis=1, keepdims=True) ** -1 * np.ones((40, 18)) * np.sign(np.random.default_rng(0).standard_normal((40, 18)))
    share = np.random.default_rng(1).dirichlet(np.ones(40))
    share[7] = 0
    g.set_wants(1, table, share / share.sum())
    g._draw([0, 1])
    assert torch.equal(g.S["wants"][0], torch.eye(18, device="cuda")[0].expand_as(g.S["wants"][0]))
    drawn = g.S["wants"][1].flatten(0, 2)
    near = drawn @ torch.tensor(table, device="cuda", dtype=torch.float32).T
    counts = torch.bincount(near.argmax(1), minlength=40).cpu().numpy() / len(drawn)
    assert near.amax(1).min() > 0.9999 and counts[7] == 0
    np.testing.assert_allclose(counts, share / share.sum(), atol=5 * np.sqrt(0.25 / len(drawn)))


def test_sampling_follows_the_priorities():
    configure_runtime()
    g = stacked(ARMS[:2], [state(1), state(2)], StackedTD7)
    g.train([200, 200])
    leaf = g.leaf.double()
    for level, below in ((g.low, 32), (g.mid, 32**2), (g.top, 32**3)):
        torch.testing.assert_close(level, leaf.view(2, -1, below).sum(-1))
    g.S["slot"].zero_()
    g._draw_rows()
    total = leaf.cumsum(1)
    expected = torch.searchsorted(total, g.S["u"][:, 0].double() * total[:, -1:])
    assert (expected != g.index).sum() <= 1  # a draw on the edge of two rows may round either way
    torch.testing.assert_close(g.S["batch"][1], g.rows[1, g.index[1]])


def test_every_update_of_a_burst_has_its_own_goal():
    """set_goals: with a signed coordinate or pay as goal the wants are set_goal's; a goal that holds pay itself gives unit wants, itself in a quarter, and
    the goals keep in step with the updates over chunks and from odd counts."""
    configure_runtime()
    arm = LearnerArm(seed=1, play=True, mean_target=True, target_update_rate=50)
    g, eye = stacked([arm] * 2, [state(1), state(2)], StackedTD7), np.eye(18, dtype=np.float32)
    u = torch.rand(2, stack.CHUNK, 3, 3, 256, device="cuda")
    for goal in (eye[0], eye[4], -eye[9]):
        g.set_goal(0, goal)
        ours = g.goal_wants(u[0], torch.tensor(goal, device="cuda").repeat(stack.CHUNK, 1), arm.practise, 1 - arm.bare)
        torch.testing.assert_close(ours, g.draw_wants(u)[0], atol=2e-7, rtol=0)
    drawn, draw = [], g._draw
    g._draw = lambda active: (draw(active), drawn.append(g.S["wants"].clone()))
    rng = np.random.default_rng(3)
    for updates in (251, 130):
        drawn.clear()
        late = g.steps[0] % 2
        goals = rng.standard_normal((updates, 18)).astype(np.float32)
        goals /= np.linalg.norm(goals, axis=1, keepdims=True)
        goals[100:110] = eye[0]
        g.set_goals(0, goals)
        g.train([updates, 0])
        wants = torch.cat([x[0] for x in drawn])[late : late + updates]
        torch.testing.assert_close(wants.norm(dim=-1), torch.ones(wants.shape[:-1], device="cuda"))
        own, pay = (torch.tensor(x, device="cuda")[:, None, None] for x in (goals, np.repeat(eye[:1], updates, 0)))
        is_own, is_pay = ((wants - x).abs().amax(-1) < 1e-6 for x in (own, pay))
        assert is_pay[100:110].all() and is_own[100:110].all()
        rest = np.r_[0:100, 110:updates]
        assert (is_own[rest].float().mean((1, 2)) - 0.25).abs().max() < 0.1 and (is_pay[rest].float().mean() - 0.5).abs() < 0.01
        between = (wants - (wants * own).sum(-1, keepdim=True) * own)  # what is left of a want without its goal lies along pay without its goal
        side = pay - (pay * own).sum(-1, keepdim=True) * own
        off = between - (between * side).sum(-1, keepdim=True) / side.square().sum(-1, keepdim=True).clamp(min=1e-12) * side
        assert off[rest].abs().max() < 1e-5
    # and changes can stay in the units of the first rows
    n = g.scale_rows[0] = g.size[0] // 2
    rows = g.rows[0, :n].clone()
    g.staging.normal_()
    g.append([5, 5])
    torch.testing.assert_close(g.S["change_scale"][0], rows[:, -2].std() / rows[:, 56:-2].square().mean(0).sqrt())
