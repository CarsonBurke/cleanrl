"""Worth of a far better way when the held way is a strict local best.

pay = c + A Y - d A^2 - k A^4/2,  Y = A th + e,  th ~ N(m,P), e ~ N(0,s^2), t = A^2.
Closed forms against draws of the body's own law; no way is searched for.
"""
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(1)
F = lambda x, d, k: (np.maximum(x-d, 0)**2 - np.maximum(x-d-k, 0)**2)/(2*k)
def pos2(x, v):
    r = np.sqrt(v); return (x*x+v)*norm.cdf(x/r) + x*r*norm.pdf(x/r)
def Bf(v, m, d, k): return (pos2(m-d, v)-pos2(m-d-k, v))/(2*k)
def dB(v, m, d, k):  # half the mean curvature of F: 1/k on (d, d+k)
    r = np.sqrt(v); return (norm.cdf((d+k-m)/r)-norm.cdf((d-m)/r))/(2*k)
R = lambda T, P, s: P*P*T/(s*s+P*T)
C = lambda t, m, d, k: (d-m)*t + k*t*t/2

m, d, k, P, s = 0., 1., .5, .5, 1.
N = 4_000_000
th = m+np.sqrt(P)*rng.standard_normal(N)
grid = np.linspace(0, 1, 2001)
x = np.linspace(-1, 4, 41)
print("F vs best t on a grid, worst gap", np.abs(((x[:, None]-d)*grid-k*grid**2/2).max(1)-F(x, d, k)).max())
for g in (.05, .2, .5):
    u = np.sqrt(2*k*g) if g <= k/2 else g+k/2
    print(f"chance gap>{g}: drawn {np.mean(F(th,d,k)>g):.5f} formula {norm.sf((d+u-m)/np.sqrt(P)):.5f}")
print("\nhold t for j uses, then act on the new mean; life n; drawn (se) vs formula")
for n, j, t in ((2, 1, .5), (100, 1, 1.), (100, 10, .3), (100, 20, .02)):
    ybar = th*np.sqrt(j*t)+s*rng.standard_normal(N)      # sufficient reading of j uses at t
    mu = (m*s*s+P*np.sqrt(j*t)*ybar)/(s*s+P*j*t)
    a = np.clip((mu-d)/k, 0, 1)
    w = j*((th-d)*t-k*t*t/2)+(n-j)*((th-d)*a-k*a*a/2)
    f = (n-j)*Bf(R(j*t, P, s), m, d, k)-j*C(t, m, d, k)
    print(f"n={n:3d} j={j:2d} t={t:4.2f}: {w.mean():9.4f} ({w.std()/N**.5:.4f})  {f:9.4f}")
h = 1e-5
print("\nslope of B, difference vs formula", max(abs((Bf(v+h,m,d,k)-Bf(v-h,m,d,k))/2/h-dB(v,m,d,k)) for v in (.05,.1,.3,.5)))
print("\nslope in t of the worth of that way (n=100, j=10), at the t already held")
for P2 in (P, 2.):
    print(f"P={P2}, chance of any gap {norm.sf((d-m)/np.sqrt(P2)):.3f}")
    for t in (.0005, .002, .005, .01, .02, .05, .1, .3):
        n, j = 100, 10; T = j*t; v = R(T, P2, s)
        dv = P2*P2*s*s/(s*s+P2*T)**2*j
        print(f"t={t:6.4f} gain side {(n-j)*dB(v,m,d,k)*dv:9.4f} cost side {j*((d-m)+k*t):8.4f} worth {(n-j)*Bf(v,m,d,k)-j*C(t,m,d,k):8.4f}")
print("\nceiling on the excess of any rule: ", {n: round(float(sum(Bf(R(j,P,s),m,d,k) for j in range(1,n))),4) for n in (2,10,100)})
print("same ceiling, P=2: ", {n: round(float(sum(Bf(R(j,2.,s),m,d,k) for j in range(1,n))),4) for n in (2,10,100)})

# Pay spread under a held noisy rule against the gain of another rule: exact sums, small
# random deterministic bodies with age in the state, one-hot classes (every act tried).
r = np.random.default_rng(2); worst = 0; slack = []
for _ in range(2000):
    S, A, H = 3, 3, 4
    nx = r.integers(0, S, (H, S, A)); pay = r.standard_normal((H, S, A))
    p = r.dirichlet(np.ones(A), (H, S)); q = r.dirichlet(np.ones(A)*.3, (H, S))
    V = np.zeros((H+1, S)); W = np.zeros((H+1, S)); Var = np.zeros((H+1, S)); Q = np.zeros((H, S, A))
    for h in range(H-1, -1, -1):
        Q[h] = pay[h]+V[h+1][nx[h]]; V[h] = (p[h]*Q[h]).sum(1)
        W[h] = (q[h]*(pay[h]+W[h+1][nx[h]])).sum(1)
        Var[h] = (p[h]*((Q[h]-V[h][:, None])**2+Var[h+1][nx[h]])).sum(1)
    def visits(pi):
        o = np.zeros((H, S, A)); at = np.eye(S)[0]
        for h in range(H):
            o[h] = at[:, None]*pi[h]; at = np.bincount(nx[h].ravel(), o[h].ravel(), S)
        return o
    dp, dq = visits(p), visits(q); hit = dq > 0
    assert (dp[hit] > 0).all()
    gain = W[0, 0]-V[0, 0]
    assert abs(gain-(dq*(Q-V[:H, :, None])).sum()) < 1e-9
    bound = np.sqrt((dq[hit]**2/dp[hit]).sum()*Var[0, 0])
    worst = max(worst, gain/bound); slack.append(abs(gain)/bound)
print(f"\ngain over its ceiling from the spread of pay: largest {worst:.3f} (must be <= 1), middle size {np.median(slack):.3f}")

# Sign of that slope in v = R(jt), x = d-m > 0 (Astra): one interval at most; none for P=.5.
v = np.linspace(1e-3, 1, 200001)[:-1]
for P2 in (.5, 2.):
    u = v*P2; n, j, x = 100, 10, d-m
    gain = (n-j)*(P2-u)**2*dB(u, m, d, k)/s**2; cost = x+k*s*s*u/(j*P2*(P2-u))
    T = s*s*u/(P2*(P2-u)); ok = T <= j                        # t <= 1
    cap = (n-j)*(P2-u)**2/s**2*np.exp(-x*x/(2*u))/(2*np.sqrt(2*np.pi*u))
    up = (gain > cost) & ok; edges = np.flatnonzero(np.diff(up.astype(int)))
    print(f"P={P2}: slope upward on {int(up[0])+int((np.diff(up.astype(int))==1).sum())} interval(s), t from/to {np.round(T[edges]/j,4)}; cap peaks {cap.max():.3f} at v={u[cap.argmax()]:.4f}, cap>=gain {bool((cap>=gain-1e-12).all())}")

print("\nsame total practice T=1, P=2, n=100, uses j of size 1/j (referee)")
print({j: round(float((100-j)*Bf(R(1., 2., s), m, d, k)-j*C(1/j, m, d, k)), 2) for j in (1, 2, 10, 50)})
print("one use of t=.001 as reading noise falls:", {q: round(float(99*Bf(R(.001, 2., q), m, d, k)-C(.001, m, d, k)), 3) for q in (1., .1, .01, .001)})
