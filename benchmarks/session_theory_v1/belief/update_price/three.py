# Astra's three-turn failure of looking one write ahead: v = Var b = 1, N = 3. Twice-pay gain over rest of: act 1/4, then the guess, then the guess. Exact up to one numerical integral over the first reading.
import numpy as np
from fractions import Fraction as F
u=np.linspace(0,30,300001);print('one write ahead at birth: best gain %.4f at step %.3f (rest = 0)'%((2*u*u/(2+u*u)-u*u).max(),u[(2*u*u/(2+u*u)-u*u).argmax()]))
a=.25;p=1-a*a/(2+a*a);sd=a/(2+a*a)**.5;x,w=np.polynomial.hermite_e.hermegauss(200);m=sd*x;w=w/w.sum()
# after act a: th|y has mean m, doubt p; key u+E[b|th] part: u - a/2, chance 1+1/2
d2=p*p*(m-a/2)**2/(1.5+p*(m-a/2)**2);first=a*a/(2+a*a)
print('p %.6f = 32/33 %s | gain -a^2 + 2 fall1 + E fall2 = %.6f ; Astra bound 13/4400 = %.6f'%(p,abs(p-32/33)<1e-12,-a*a+2*first+(w*d2).sum(),13/4400))
