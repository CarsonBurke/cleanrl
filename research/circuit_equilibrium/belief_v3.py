"""Exact conditional moments for a mixture of rank-one sign circuits.

Each possible pairing induces a bipartite graph. A component has one
unobserved common sign. Only the relative signs inside it are identified.
This representation also answers counterfactual queries about the update.
"""
import torch


class Belief:
    def __init__(self, ids, cuts, alphabet):
        k = alphabet**2
        self.edges = torch.stack([
            torch.stack([alphabet * ids[:, i] + ids[:, j], k + alphabet * ids[:, u] + ids[:, v]])
            for i, j, u, v in cuts
        ])
        self.root = torch.arange(2*k, device=ids.device).expand(len(cuts), -1).clone()
        self.sign = torch.ones_like(self.root, dtype=torch.float64)
        self.weight = self.sign.new_full((len(cuts),), 1/len(cuts))

    def factors(self):
        i, j = self.edges.unbind(1)
        a, b = self.root.gather(1, i), self.root.gather(1, j)
        # A nonconstant prediction is the product of two independent root
        # signs. Distinct unordered pairs are orthogonal under the prior.
        key = a.minimum(b) * self.root.size(1) + a.maximum(b)
        key = torch.where(a == b, -1, key)
        scale = self.sign.gather(1, i) * self.sign.gather(1, j)
        return key, scale

    def moments(self):
        key, scale = self.factors()
        per_cut = (key == -1) * scale
        mean = self.weight @ per_cut
        same = key.unsqueeze(2) == key.unsqueeze(1)
        second = ((self.weight[:, None] * scale).unsqueeze(2) * same * scale.unsqueeze(1)).sum(0)
        return mean, second - mean.outer(mean)

    def condition(self, query, outcome):
        i, j = self.edges.index_select(2, query.reshape(1)).squeeze(2).unbind(1)
        row = torch.arange(len(self.weight), device=i.device)
        a, b = self.root[row, i], self.root[row, j]
        relative = outcome * self.sign[row, i] * self.sign[row, j]
        likelihood = torch.where(a == b, (1 + relative) / 2, 0.5)
        self.weight *= likelihood
        self.weight /= self.weight.sum()
        move = (self.root == b[:, None]) & (a != b)[:, None]
        self.sign = torch.where(move, self.sign * relative[:, None], self.sign)
        self.root = torch.where(move, a[:, None], self.root)

    def utility(self, groups):
        """Expected improvement in best action on a uniform future context.

        Binary observations make the conditional mean update exactly affine.
        Multiply through by outcome probability to avoid impossible divisions.
        """
        mean, cov = self.moments()
        score = mean.view(-1, groups).amax(1).mean()
        plus = (1 + mean[:, None]) * mean[None, :] + cov
        minus = (1 - mean[:, None]) * mean[None, :] - cov
        future = (plus.view(len(mean), -1, groups).amax(2) +
                  minus.view(len(mean), -1, groups).amax(2)).mean(1) / 2
        return mean, cov, future - score
