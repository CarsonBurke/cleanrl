"""How unlike must ways be, in what they pay after practice, for practising a second way to be right once one way pays x?
Outcomes s*Y with Y uniform on [1, 1+w] and no scale stated (ds/s), a stand-in shape. Practice gives up m episodes of x; if the new way is better it is
kept, else one goes back. x cancels: try iff E(Y2/Y1 - 1)+ > m/(h - m). Laws by hand (Astra), checked here by sums."""
import numpy as np
from scipy.optimize import brentq
def e(w): b = 1+w; return ((b*b*np.log(b)-(b*b-1)/2)/2-w*w/2)/w**2
g = (np.arange(4000)+.5)/4000
for w in (.3, 1., 5.):
    y = 1+w*g; assert abs(np.maximum(y[None]/y[:, None]-1, 0).mean()-e(w)) < 1e-6
assert abs(e(1.)-(2*np.log(2)-1.25)) < 1e-12
def q2(t): return 2-(2/3)*(8-t**3)/(4-t*t)
for t in (1.0001, 1.5, 1.9):                                       # two known ways, larger/smaller = t: chance the third beats both
    y = t+(2-t)*g; assert abs((y*(2-y)).sum()/y.sum()-q2(t)) < 1e-6
print("two known ways: chance the third is best", {t: round(q2(t), 3) for t in (1.0001, 1.25, 1.5, 1.9)})
print("largest way may pay this many times the smallest before trying is right (rows: episodes of practice given up; columns: episodes left 90, 50, 20)")
for m in (1, 2, 5, 10, 20):
    print(f"{m:3d}", *(f"{1+brentq(lambda w: e(w)-m/(h-m), 1e-3, 1e6):9.2f}" if h > m else "    never" for h in (90, 50, 20)))
