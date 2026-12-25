"""Contracts of perceptron_action_critic_v1: credit, trust region, sigma direction, targets and captured updates."""
import copy

import pytest
import torch

from cleanrl.perceptron_critic import ppo_continuous_action_perceptron_action_critic_v1 as pc

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
N, M = 512, 134


def make(critic_input="action_du", **kw):
    torch.manual_seed(1)
    args = pc.Args(critic_input=critic_input, compile=False, capture_update=False, **kw)
    actor = pc.PerceptronActor(17, 6).cuda()
    with torch.no_grad():
        actor.mu_3.normal_(0, 0.3)
        actor.log_sigma.uniform_(-2.5, -0.5)
    critic = pc.ActionVisibleCritic(17, 6, M, critic_input).cuda()
    return args, actor, critic, torch.randn(N, 17, device="cuda")


def mus(actor):
    return tuple(m.detach() for m in actor.mus)


def test_actor_forward_matches_perturbed_weights():
    """delta_u = dW @ h of the perturbed network reproduces that network's action."""
    _, actor, _, x = make()
    W = [m + 0.1 * torch.randn_like(m) for m in mus(actor)]
    u, h = [], x
    for w in W:
        u.append(torch.cat([h, torch.ones(N, 1, device="cuda")], -1) @ w.T)
        h = torch.tanh(u[-1])
    zero, one = torch.zeros(17, device="cuda"), torch.ones(17, device="cuda")
    _, du, _, _ = actor.compute_local_perturbations(x.clamp(-10, 10), torch.cat(u, -1), zero, one)
    torch.testing.assert_close(pc.actor_forward(x, du, mus(actor)), h, atol=1e-5, rtol=0)


@pytest.mark.parametrize("critic_input", ["action", "action_du"])
def test_credit_gives_the_objective_gradient(critic_input):
    """E[credit h^T] and g_log_sigma are the derivatives of E[Q] along mu (layer 3) and sigma."""
    args, actor, critic, x = make(critic_input)
    critic.requires_grad_(False)
    credit, g_ls, direct, cache = pc.perceptron_credit(actor, critic, x, 256)
    assert (direct.abs().sum() > 0) == critic.sees_du
    z = torch.randn(256, N, M, device="cuda")
    m, ls = mus(actor), actor.log_sigma.detach()

    def objective(mu3, log_sigma):
        s = pc.mean_noise_scale(x, m, log_sigma.exp())
        act = lambda e: pc.actor_forward(x, s * e, (m[0], m[1], mu3))  # noqa: E731
        ref = pc.mean_noise_scale(x, m, ls.exp())
        return sum(critic(x, act(k * e), s * k * e / ref)[0].double().mean() for e in z for k in (1, -1)) / 512

    d = torch.randn_like(m[2])
    fd = (objective(m[2] + 1e-2 * d, ls) - objective(m[2] - 1e-2 * d, ls)) / 2e-2
    h2 = cache["h_augs"][2]
    analytic = ((credit[:, 128:].T @ h2 / N) * d).sum()
    if critic_input == "action":
        torch.testing.assert_close(analytic.double(), fd, rtol=0.05, atol=2e-3)
    e = torch.randn(M, device="cuda")
    fd = (objective(m[2], ls + 1e-2 * e) - objective(m[2], ls - 1e-2 * e)) / 2e-2
    torch.testing.assert_close((g_ls * e).sum().double(), fd, rtol=0.1, atol=5e-3)


def test_joint_step_spends_exactly_the_layer_budget():
    args, actor, critic, x = make(actor_kl_target=3e-5)
    credit, g_ls, _, cache = pc.perceptron_credit(actor, critic, x, 2)
    steps, d_ls = pc.joint_natural_step(actor, credit, g_ls, cache, args)
    for h, d, var, sl in zip(cache["h_augs"], steps, (cache["var_u"],) * 3, actor.layer_slices):
        s = d_ls[sl].double()
        kl = (0.5 * ((-2 * s).exp() * (1 + (h @ d.T).double().square() / var[:, sl]) - 1) + s).sum(-1).mean()
        assert abs(float(kl) / 1e-5 - 1) < 0.03


@pytest.mark.parametrize("sign", [1, -1])
def test_sigma_follows_curvature(sign):
    """No bonus: sigma grows where Q is convex in the action and shrinks where it is concave."""
    args, actor, _, x = make("action")

    class Bowl(torch.nn.Module):
        sees_du = False

        def forward(self, x, a, du):
            return sign * a.square().sum(-1), None

    before = actor.log_sigma.detach().clone()
    with torch.no_grad():
        actor.mu_3.zero_()
    pc.actor_update(actor, Bowl(), x, args)
    assert (sign * (actor.log_sigma - before)[128:] > 0).all()


@pytest.mark.parametrize("target", ["trajectory", "fresh"])
def test_targets_and_captured_parity(target):
    """Targets match a direct computation, and the captured compiled step equals the eager one."""
    args, actor, critic, x = make(critic_target=target, use_q_clamp=False)
    fast_args = copy.copy(args)
    fast_args.compile = fast_args.capture_update = True
    slow, fast = (pc.ActionVisibleLearner(copy.deepcopy(critic), actor, a, torch.device("cuda")) for a in (args, fast_args))
    B = args.critic_batch_size
    zero, one = torch.zeros(17, device="cuda"), torch.ones(17, device="cuda")
    batches = [
        (torch.randn(B, 17, device="cuda"), torch.randn(B, 17, device="cuda"), torch.randn(B, M, device="cuda"), torch.randn(B, M, device="cuda"),
         torch.randn(B, device="cuda"), torch.zeros(B, device="cuda"), torch.zeros(B, device="cuda"), torch.randn(B, M, device="cuda"))
        for _ in range(4)
    ]
    for learner in (slow, fast):
        learner._stage_iteration_state(actor, zero, one)
    raw, raw2, u, u2, rew, _, _, xi = batches[0]
    with torch.no_grad():
        x1, _, _, d1 = actor.compute_local_perturbations(raw, u, zero, one)
        x2, _, _, d2 = actor.compute_local_perturbations(raw2, u2, zero, one)
        if target == "fresh":
            s = pc.mean_noise_scale(x2, mus(actor), actor.sigma)
            torch.testing.assert_close(s, actor.forward_mean_detached(x2)["scale_u"])
            q2 = sum(critic(x2, pc.actor_forward(x2, s * e, mus(actor)), e)[0] for e in (xi, -xi)) / 2
        else:
            q2 = critic(x2, torch.tanh(u2[:, 128:]), d2)[0]
        expected = (rew + 0.99 * q2 - critic(x1, torch.tanh(u[:, 128:]), d1)[0]).abs()
    for i, batch in enumerate(batches):
        td_slow, td_fast = slow.step(batch)[0].clone(), fast.step(batch)[0].clone()
        if i == 0:
            torch.testing.assert_close(td_slow, expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(td_slow, td_fast, atol=2e-3, rtol=2e-3)
