"""Implicit product circuits. Only the spans touched by observations are needed."""
import torch


class Side:
    def __init__(self, train, axes):
        self.train = train
        self.axes = axes
        gram = self.kernel(train)
        values, vectors = torch.linalg.eigh(gram)
        keep = values > values[-1] * len(gram) * torch.finfo(gram.dtype).eps
        self.basis = vectors[:, keep] / values[keep].sqrt()
        self.features = vectors[:, keep] * values[keep].sqrt()

    def kernel(self, data):
        # Stream factors to avoid materializing [order, queries, train].
        result = data.new_ones(len(data), len(self.train))
        for axis in self.axes:
            result *= data[:, axis] @ self.train[:, axis].T
        return result

    def project(self, data):
        return self.kernel(data) @ self.basis


class ProductCircuit:
    def __init__(self, train, partitions, cost):
        self.cost = cost
        self.sides = []
        axes = set(range(train.size(1)))
        for cut in partitions:
            if not set(cut) < axes or not cut or len(set(cut)) != len(cut):
                raise ValueError("Expected a nonempty proper subset of distinct axes")
            self.sides.append((Side(train, cut), Side(train, sorted(axes.difference(cut)))))
        self.pairs = [(l.features, r.features) for l, r in self.sides]
        self.z = [train.new_zeros(l.size(1), r.size(1)) for l, r in self.pairs]

    @staticmethod
    def evaluate(pairs, weights):
        return sum(((l @ w) * r).sum(1) for (l, r), w in zip(pairs, weights))

    def predict(self, data):
        pairs = [(l.project(data), r.project(data)) for l, r in self.sides]
        return self.evaluate(pairs, self.w)

    def adjoint(self, e):
        return [l.T @ (r * e[:, None]) for l, r in self.pairs]

    def settle(self, y, tolerance=1e-7, limit=2048):
        # Sample-space resolvent. No p by p matrices, even for p = 2**40.
        n = len(y)
        kernel = sum((l @ l.T) * (r @ r.T) for l, r in self.pairs)
        step = n / kernel.diagonal().mean()
        system = kernel * (step / n)
        system.diagonal().add_(1)
        chol = torch.linalg.cholesky(system)
        for i in range(1, limit + 1):
            self.w, masses = [], []
            for z in self.z:
                u, s, vh = torch.linalg.svd(z, full_matrices=False)
                m = (s - step * self.cost).relu()
                self.w.append((u * m) @ vh)
                masses.append(m)
            if i == 1 or i % 32 == 0 or i == limit:
                e = y - self.evaluate(self.pairs, self.w)
                peak = torch.stack([torch.linalg.matrix_norm(a, 2) for a in self.adjoint(e / n)]).max()
                q = e * (self.cost / peak.clamp_min(self.cost))
                objective = 0.5 * e.square().mean() + self.cost * sum(m.sum() for m in masses)
                gap = objective - (q @ (y - 0.5 * q)) / n
                if gap <= tolerance or i == limit:
                    break
            reflected = [2 * w - z for w, z in zip(self.w, self.z)]
            residual = y - self.evaluate(self.pairs, reflected)
            message = torch.cholesky_solve(residual[:, None], chol).flatten() / n
            self.z = [w + step * a for w, a in zip(self.w, self.adjoint(message))]
        return dict(iterations=i, objective=float(objective), gap=float(gap),
                    spans=[list(w.shape) for w in self.w],
                    ranks=[int((m > 1e-9).sum()) for m in masses],
                    masses=[float(m.sum()) for m in masses])
