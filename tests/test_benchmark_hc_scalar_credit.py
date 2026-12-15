"""GPU contracts for the one-observation HalfCheetah prediction diagnostic."""
import torch

from scripts.benchmark_hc_scalar_credit import LAGS, RULES, UpdateRules, errors, pair_indices, prepare


def test_no_lane_episode_or_split_leakage():
    rows = torch.arange(160000, device="cuda")
    for lag in LAGS:
        support, query = pair_indices(2, lag, "cuda")
        assert (query % 16 == support % 16).all()
        assert (query // 16000 == support // 16000).all()
        assert (query == support + 16 * lag).all()
        for start, stop in ((4, 7), (7, 8), (8, 10)):
            a, b, c, d = prepare(rows[:, None], rows, start, stop, lag)
            assert torch.equal(a[:, 0], b) and torch.equal(c[:, 0], d)
            assert b.min() == start * 16000 and d.max() == stop * 16000 - 1


def test_rank_rules_match_explicit_kalman_update():
    torch.manual_seed(1)
    x = torch.randn(128, 24, device="cuda", dtype=torch.float64)
    x[:, -1] = 1
    rule = UpdateRules(24).cuda().double()
    residual = torch.randn(len(x), device="cuda", dtype=x.dtype)
    delta = rule(x, residual)
    for index, name in enumerate(("rank1", "rank4")):
        loading = rule.loading[index]
        covariance = torch.diag(rule.log_base[index].exp()) + loading @ loading.T
        numerator = x @ covariance
        expected = numerator * residual[:, None] / (1 + (x * numerator).sum(1, keepdim=True))
        torch.testing.assert_close(delta[RULES.index(name)], expected)
    assert rule(x, torch.zeros_like(residual)).count_nonzero() == 0


def test_bias_only_and_disjoint_update_parameters():
    torch.manual_seed(1)
    rule = UpdateRules(8).cuda()
    rule.persist.data.fill_(.7)
    x, query = torch.randn(2, 64, 8, device="cuda")
    x[:, -1] = query[:, -1] = 1
    past, target = torch.randn(2, len(x), device="cuda")
    loss = errors(rule(x, past), query, target)
    torch.testing.assert_close(loss[0], target.square())
    torch.testing.assert_close(loss[1], (.7 * past - target).square())
    loss[RULES.index("rank1")].mean().backward()
    for name, param in rule.named_parameters():
        nonzero = param.grad is not None and bool(param.grad.count_nonzero())
        assert nonzero == (name in {"loading.0", "log_base.0"})


def test_support_shuffle_holds_future_rows_and_age_fixed():
    from scripts.benchmark_hc_scalar_credit import shuffled_support
    torch.manual_seed(1)
    rules = UpdateRules(24).cuda()
    x, query = torch.randn(2, 48, 24, device="cuda")
    error, target = torch.randn(2, 48, device="cuda")
    update = rules(x, error)[-1].view(-1, 16, 24)
    reference = torch.stack([((update.roll(i, 1).reshape_as(query) * query).sum(-1) - target).square()
                             for i in range(1, 16)]).mean(0)
    torch.testing.assert_close(shuffled_support(rules, (x, error, query, target), -1), reference)
