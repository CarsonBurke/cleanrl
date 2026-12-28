"""How much do small acts tell about a far one on a body without noise?

Exact Gaussian conditioning, high precision (mpmath) so rounding does not play the part of noise.
1. F(h) = h(1-h^2) U + h^2 th (Astra): F(1) = th.  2. A smooth law with length ell, and one with
kinks (Matern 1/2, 3/2), read on a band [-b,b]; share of the variance of F(1) left unresolved.
"""
import mpmath as mp
mp.mp.dps = 80

def left(cov, reads, far, miss):
    n = len(reads)
    K = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            K[i, j] = cov(reads[i], reads[j])+(miss**2 if i == j else 0)
    c = mp.matrix([cov(far, r) for r in reads])
    return cov(far, far)-(c.T*mp.lu_solve(K, c))[0]

s2, P = mp.mpf(1), mp.mpf(2)
ast = lambda a, b: a*(1-a*a)*b*(1-b*b)*s2+a*a*b*b*P
h = mp.mpf('.01')
print("Astra's body, var of F(1) = 2; left after one read at .01:", mp.nstr(left(ast, [h], mp.mpf(1), mp.mpf(0)), 8),
      "| formula", mp.nstr(P-P**2*h**2/(s2*(1-h*h)**2+P*h*h), 8), "| after +.01 and -.01:", mp.nstr(left(ast, [h, -h], mp.mpf(1), mp.mpf(0)), 3))
for miss in ('1e-6', '1e-4', '1e-3', '1e-2'):
    print(f"  same two reads, each off by an independent {miss}: left {mp.nstr(left(ast, [h, -h], mp.mpf(1), mp.mpf(miss)), 4)} of 2")

laws = {"smooth, length 1": lambda a, b: mp.e**(-(a-b)**2/2), "smooth, length .3": lambda a, b: mp.e**(-(a-b)**2/(2*mp.mpf('.09'))),
        "one slope, length 1": lambda a, b: (1+mp.sqrt(3)*abs(a-b))*mp.e**(-mp.sqrt(3)*abs(a-b)),
        "kinks, length 1": lambda a, b: mp.e**(-abs(a-b))}
print("\nshare of the variance of F(1) left after 21 even reads on [-b,b]; columns: reads off by 0, 1e-6, 1e-3, 1e-1 (F has sd 1)")
for name, cov in laws.items():
    for b in ('.1', '.3', '.6'):
        b = mp.mpf(b); reads = [b*(mp.mpf(i)/10-1) for i in range(21)]
        print(f"{name:20s} b={mp.nstr(b,2):>4s} ", " ".join(f"{mp.nstr(left(cov, reads, mp.mpf(1), mp.mpf(e)), 3):>10s}" for e in ('0', '1e-6', '1e-3', '1e-1')))
