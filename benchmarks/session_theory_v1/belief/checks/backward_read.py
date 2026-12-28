"""One backward pass over the lived rows as a read of the slope (Astra): identity and energy check.

Rows of any kind for the identity; scores of mean 0, variance 1 given the past for the energy.
"""
import numpy as np
r = np.random.default_rng(3); H, n = 40, 5
worst = 0
for _ in range(200):
    x = r.standard_normal((H+1, n)); x[H] = 0; R = r.standard_normal(H); s = r.standard_normal(H); B = r.standard_normal(H); b0 = r.standard_normal(n)
    b = b0.copy(); T = 0
    for i in range(H-1, -1, -1):
        y = R[i]+x[i+1]@b; T += s[i]*(y-B[i]); b = b+x[i]*(y-x[i]@b)/(1+x[i]@x[i])
    d = np.zeros(n); T2 = 0
    for i in range(H):
        Z = s[i]+x[i]@d; T2 += Z*R[i]-s[i]*B[i]; d = d+x[i+1]*(Z-x[i+1]@d)/(1+x[i+1]@x[i+1])
    worst = max(worst, abs(T-T2-d@b0))
print("backward read less forward form, largest", worst)
N = 200_000                                     # features that follow the scores, so rows are not independent of the past
x = np.zeros((N, n)); d = np.zeros((N, n)); E = np.zeros(N); w = r.standard_normal((n, n))*.3; u = r.standard_normal(n)
for i in range(H):
    s = r.standard_normal(N); Z = s+(x*d).sum(1)
    x = np.tanh(x@w+np.outer(s, u)) if i < H-1 else np.zeros((N, n))
    q = 1+(x*x).sum(1); e = (Z-(x*d).sum(1))/q; d += x*e[:, None]; E += q*e*e
t = (d*d).sum(1)+E
print(f"energy {t.mean():.3f} (se {t.std()/N**.5:.3f}) against I = {H}")

# A supplied finite change with likelihood ratio rho a turn: reverse pass against its forward form.
worst = 0
for _ in range(200):
    x = r.standard_normal((H+1, n)); x[H] = 0; R = r.standard_normal(H); rho = np.exp(r.standard_normal(H)*.3); s = rho-1; B = r.standard_normal(H); b0 = r.standard_normal(n)
    b = b0.copy(); T = 0
    for i in range(H-1, -1, -1):
        y = R[i]+x[i+1]@b; T += s[i]*(y-B[i]); b = b+x[i]*(rho[i]*y-s[i]*B[i]-x[i]@b)/(1+x[i]@x[i])
    d = np.zeros(n); T2 = 0
    for i in range(H):
        U = x[i]@d; Z = U+(1+U)*s[i]; T2 += Z*R[i]-(1+U)*s[i]*B[i]; d = d+x[i+1]*(Z-x[i+1]@d)/(1+x[i+1]@x[i+1])
    worst = max(worst, abs(T-T2-d@b0)/(1+abs(T)))
print("finite change, reverse less forward, largest relative", worst)
