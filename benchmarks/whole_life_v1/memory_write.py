"""The write of the one memory: along the doubt for the key, one step at a time or a stretch in one pass.

State: M (keys x columns), what is believed, and P (keys x keys), the doubt. A row is a key k, what was seen y (columns), and one noise v.

    g = P k / (v + k' P k)      M += g (y - k' M)'      P -= g (P k)'

A stretch of rows from one state needs one Cholesky, k P k' + v I = L L'. With white = L^-1 (y - k M), the belief about row j held after rows 0..i is
k_j M + sum over l <= i of L[j, l] white[l]. All functions take leading batch axes and are differentiable.
"""

import torch


def write_step(M, P, k, y, noise):
    """One row. Returns the new state and the error that was written."""
    Pk = P @ k[..., None]
    g = Pk / (noise + k[..., None, :] @ Pk)
    error = y - (k[..., None, :] @ M).squeeze(-2)
    return M + g * error[..., None, :], P - g @ Pk.mT, error


def claim_noise(rows, gamma, like):
    """Noise of rows ``claim(j) - gamma claim(j + 1) = pay`` when it is each claim that is uncertain, by 1, and not each pay: neighbours share it."""
    H = torch.eye(rows, rows + 1, device=like.device, dtype=like.dtype) - gamma * torch.eye(rows + 1, device=like.device, dtype=like.dtype)[1:]
    return H @ H.mT


def stretch(M, P, k, y, noise, shape=None):
    """Rows in order. Returns L, white, and the errors each row met when it was written. ``shape``: noise shared between rows, as from claim_noise."""
    shape = torch.eye(k.shape[-2], device=k.device, dtype=k.dtype) if shape is None else shape
    L = torch.linalg.cholesky(k @ P @ k.mT + noise * shape)
    white = torch.linalg.solve_triangular(L, y - k @ M, upper=False)
    return L, white, white * L.diagonal(dim1=-2, dim2=-1)[..., None]


def after(M, P, k, L, white):
    """The state after the stretch."""
    W = torch.linalg.solve_triangular(L, k @ P, upper=False)
    return M + W.mT @ white, P - W.mT @ W


def errors_foretold(M, k, y, L, white):
    """[..., j, i, column]: row j less what was believed of it after row i. Of use for i < j; i = j - 1 is the error written."""
    return (y - k @ M)[..., :, None, :] - (L[..., None] * white[..., None, :, :]).cumsum(-2)


def fade(P, prior, keep):
    """Old rows count ``keep`` times as much; the doubt goes back towards the prior's. M stays."""
    inverse = lambda A: torch.cholesky_inverse(torch.linalg.cholesky(A))  # noqa: E731
    return inverse(keep * inverse(P) + (1 - keep) * inverse(prior))


def check():
    g = torch.Generator("cuda").manual_seed(1)
    draw = lambda *s: torch.randn(*s, device="cuda", dtype=torch.float64, generator=g)  # noqa: E731
    k, y, M, A = draw(2, 40, 16), draw(2, 40, 3), draw(2, 16, 3), draw(2, 16, 16)
    P = A @ A.mT / 16
    L, white, errors = stretch(M, P, k, y, 0.1)
    ahead, end = errors_foretold(M, k, y, L, white), after(M, P, k, L, white)
    worst = 0.0
    for i in range(40):
        M, P, error = write_step(M, P, k[:, i], y[:, i], 0.1)
        worst = max(worst, (error - errors[:, i]).abs().max().item(), ((y - k @ M)[:, i + 1 :] - ahead[:, i + 1 :, i]).abs().max().item() if i < 39 else 0)
    print(f"one pass against step by step, greatest difference: errors and foresights {worst:.1e}, end state {max((a - b).abs().max().item() for a, b in zip(end, (M, P))):.1e}")
    assert worst < 1e-9


if __name__ == "__main__":
    check()
