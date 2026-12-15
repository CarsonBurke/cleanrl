"""Can observed behavior assign terminal credit through just one weight write?

Two response rates are observable after the write. The first improves
immediate accuracy but harms the eventual outcome. The second is useful.
A third weight affects only a later read. Train the predictor on independent
completed histories. Compare gradient estimators on shared, fresh draws.
"""
import torch

from cleanrl.shared.runtime import configure_runtime


def sample(n, sigma, width, probes):
    eps = torch.randn(n, width, device="cuda")
    p = (eps[:, :3] * sigma).sigmoid()
    # Conditional on the write, independent binary answers. Keep only counts.
    counts = torch.binomial(torch.full_like(p, probes), p)
    rates = counts / probes
    return eps, p, rates


def design(rates):
    return torch.stack((torch.ones_like(rates[:, 0]), rates[:, 0] - .5, rates[:, 1] - .5), 1)


def payoff(rates, hidden):
    return .5 + (rates[:, 1] - rates[:, 0] + hidden * (rates[:, 2] - .5)) / 3


def evaluate(train, test, hidden, sigma, probes):
    # Fit only from earlier trajectories. Neither weights nor action logits
    # enter F. Its only random inputs are the two observed response counts.
    x = design(train)
    y = payoff(train, hidden)
    coef = torch.linalg.solve(x.T @ x, x.T @ y)
    eps, p, rates = test
    features = design(rates)
    forecast = features @ coef
    terminal = payoff(rates, hidden)
    score = eps / sigma
    raw = score * (terminal - coef[0])[:, None]
    # Leave one answer out of its own baseline. For a Bernoulli action a
    # with prob p, (a-p)*(a-p) times its fitted slope gives this contribution.
    # Sum over probes without materializing every answer.
    path = torch.zeros_like(raw)
    q, a = p[:, :2], rates[:, :2]
    path[:, :2] = coef[1:] * (a * (1 - q).square() + (1 - a) * q.square())
    corrected = path + score * (terminal - forecast)[:, None]
    # Exact expected payoff derivative via 1-D Gaussian quadrature on a grid.
    grid = torch.linspace(-10, 10, 20001, device=eps.device, dtype=torch.float64)
    prob = (sigma * grid).sigmoid()
    slope = ((-.5 * grid.square()).softmax(0) @ (prob * (1 - prob))) / 3
    true = eps.new_zeros(eps.shape[1])
    true[:3] = eps.new_tensor([-1., 1., hidden]) * slope
    print(f"hidden={hidden} slopes={coef[1:].tolist()} truth={true[:3].tolist()}")
    for name, g in (("raw", raw), ("actions", path), ("corrected", corrected)):
        mean = g.mean(0)
        se = g[:, :3].std(0) / len(g)**.5
        mse = (g - true).square().sum(1).mean()
        print(f"{name}: mean={mean[:3].tolist()} se={se.tolist()} squared_error={mse.item():.7g}")
        if name != "actions" or hidden == 0:
            assert ((mean[:3] - true[:3]).abs() < 6 * se + 1e-6).all()
        if name == "corrected":
            assert mean[0] < 0 < mean[1]
            assert mse < (raw - true).square().sum(1).mean()
    if hidden:
        assert path[:, 2].count_nonzero() == 0 and corrected[:, 2].mean() > 0


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    for sigma in (.012, .25):
        print(f"sigma={sigma}")
        probes = 128
        training = sample(8192, sigma, 3, probes)[2]
        test = sample(65536, sigma, 288, probes)
        for hidden in (0., 1.):
            evaluate(training, test, hidden, sigma, probes)
