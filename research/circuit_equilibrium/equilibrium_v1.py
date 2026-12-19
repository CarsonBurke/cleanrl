"""A recurrent circuit with additive branches and trainable PSD masses.

Each branch reshapes the same causal feature tensor along a different cut.
A singular mode is a pair of learned filters whose outputs multiply. The
state z retains both active modes and subthreshold evidence between updates.
"""
import torch


class Circuit:
    def __init__(self, shape, cuts, cost):
        self.shape = shape
        self.cost = cost
        grid = torch.arange(torch.Size(shape).numel(), device="cuda").reshape(shape)
        self.order = torch.stack([grid.permute(c).flatten() for c in cuts])
        self.inverse = self.order.argsort(1)
        self.width = shape[cuts[0][0]] * shape[cuts[0][1]]
        if any(shape[c[0]] * shape[c[1]] != self.width for c in cuts):
            raise ValueError("Batched cuts must have equal matrix dimensions")
        if cost <= 0:
            raise ValueError("Mass cost must be positive")
        self.z = torch.zeros_like(self.order, dtype=torch.float64)
        d = grid.numel()
        self.gram = self.z.new_zeros(d, d)
        self.drive = self.z.new_zeros(d)
        self.energy = self.z.new_zeros(())
        self.n = 0

    def observe(self, x, y):
        """Merge a stream block. No examples or activations survive the call."""
        self.gram.addmm_(x.T, x)
        self.drive.addmv_(x.T, y)
        self.energy += y @ y
        self.n += len(y)

    def pool(self, w):
        return w.gather(1, self.inverse).sum(0)

    def modes(self, z):
        return torch.linalg.svd(z.view(len(z), self.width, -1), full_matrices=False, driver="gesvdj")

    def decode(self, z, threshold):
        u, s, vh = self.modes(z)
        mass = (s - threshold).relu()
        w = ((u * mass.unsqueeze(1)) @ vh).flatten(1)
        return w, mass

    def certificate(self, w, mass):
        v = self.pool(w)
        g = self.gram @ v
        rr = (self.energy - 2 * self.drive @ v + v @ g) / self.n
        ry = (self.energy - self.drive @ v) / self.n
        corr = ((self.drive - g) / self.n)[self.order]
        peak = self.modes(corr)[1].amax()
        scale = self.cost / peak.clamp_min(self.cost)
        dual = scale * ry - 0.5 * scale.square() * rr
        primal = 0.5 * rr + self.cost * mass.sum()
        return primal, primal - dual

    def settle(self, *, local=False, tolerance=1e-7, limit=4096):
        """Two realizations of the same equilibrium, starting at the current state."""
        gram, drive = self.gram / self.n, self.drive / self.n
        branches = len(self.order)
        if local:
            # Gershgorin bound, computable by row sums and a max reduction.
            step = 1 / (branches * gram.abs().sum(1).max().clamp_min(1e-12))
        else:
            # Eliminate the shared quadratic response exactly (Douglas-Rachford).
            step = 1.0 / branches
            eye = torch.eye(len(drive), device=gram.device, dtype=gram.dtype)
            response = torch.cholesky_inverse(torch.linalg.cholesky(eye + branches * step * gram))
        threshold = step * self.cost
        z = self.z
        for i in range(1, limit + 1):
            w, mass = self.decode(z, threshold)
            if i == 1 or i % 32 == 0 or i == limit:
                primal, gap = self.certificate(w, mass)
                if gap <= tolerance or i == limit:
                    break
            if local:
                z = w + step * (drive - gram @ self.pool(w))[self.order]
            else:
                reflected = self.pool(2 * w - z)
                message = response @ (drive - gram @ reflected)
                z = w + step * message[self.order]
        self.z = z
        self.w = w
        self.mass = mass
        self.v = self.pool(w)
        self.stats = dict(iterations=i, objective=float(primal), gap=float(gap),
                          ranks=(mass > 1e-9).sum(1).tolist(), masses=mass.sum(1).tolist())
        return self.stats

    def predict(self, x):
        return x @ self.v

    def covariance(self):
        """Optimal left signal covariance in each cut, including exact null spaces."""
        u, _, _ = self.modes(self.z)
        return (u * (self.mass / self.cost).unsqueeze(1)) @ u.mT

    def susceptibility(self):
        """Response to a drive perturbation with current covariance held fixed.

        If P is pooled prior covariance, return P^(1/2)(I+P^(1/2) G
        P^(1/2))^-1 P^(1/2). Use a rectangular factor to allow rank loss.
        """
        u, _, _ = self.modes(self.z)
        left = u * (self.mass / self.cost).sqrt().unsqueeze(1)
        right = torch.eye(self.w.size(1) // self.width, device="cuda", dtype=left.dtype)
        factors = [torch.kron(a.contiguous(), right)[idx] for a, idx in zip(left, self.inverse)]
        b = torch.cat(factors, dim=1)
        b = b[:, b.square().sum(0) > 0]
        if not b.size(1):
            return torch.zeros_like(self.gram)
        h = b.T @ (self.gram / self.n) @ b
        h.diagonal().add_(1)
        return b @ torch.cholesky_solve(b.T, torch.linalg.cholesky(h))
