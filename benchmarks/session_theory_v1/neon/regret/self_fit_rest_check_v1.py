"""One bit of memory, then a report right 2/3, then a guess. Fit each code's worth to the worth of the
belief after drop+report (max of the two guesses), re-write each belief by the best fitted worth, repeat.
Every two-code partition of the four beliefs: is it a rest, and what does it pay?"""
import itertools, numpy as np
from fractions import Fraction as F
q=F(2,3)
def alpha(z):
    a=[F(0),F(0)]
    for y in (0,1):
        l=[(q if y==w else 1-q) for w in (0,1)]; m=[(1-z)*l[0],z*l[1]]; H=max(m)/sum(m)
        for w in (0,1): a[w]+=l[w]*H
    return a
def pay(z):   # real pay of a code of mean belief z
    return sum(max((1-z)*(q if y==0 else 1-q), z*(q if y==1 else 1-q)) for y in (0,1))
def go(name,b,m):
    b=[F(x) for x in b]; m=[F(x) for x in m]; r=[]
    for g in itertools.product((0,1),repeat=4):
        if g[0]!=0 or 1 not in g: continue
        z=[]; J=0
        for k in (0,1):
            M=sum(mi for mi,gi in zip(m,g) if gi==k); z.append(sum(mi*bi for mi,bi,gi in zip(m,b,g) if gi==k)/M); J+=M*pay(z[-1])
        A=[alpha(x) for x in z]; w=[[(1-bi)*a[0]+bi*a[1] for a in A] for bi in b]
        r.append((float(J),g,all(wi[gi]>wi[1-gi] for wi,gi in zip(w,g))))
    r.sort(reverse=True); print(name)
    for J,g,s in r: print(f"   {g} pays {J:.4f} {'strict rest' if s else ''}")
go("483(a)",("1/25","3/50","11/20","19/20"),("1/20","1/20","3/5","3/10"))
go("corrected",("3/10","1/3","11/20","19/20"),("1/20","1/20","3/5","3/10"))
