import numpy as np, math
from scipy.interpolate import CubicSpline
from scipy.stats import norm,binom
C=[0,0.]; [C.append((C[-1]+math.sqrt(C[-1]**2+4))/2) for _ in range(200000)];C=np.array(C)
def gain(w,h,k,c):
    j=np.arange(k+1);p0=(binom.pmf(j,k,.5)*norm.sf((c-(2*j-k))/math.sqrt(k))).sum();up,dn=norm.sf((c-k)/math.sqrt(k)),norm.sf((c+k)/math.sqrt(k));return -k+(h-k)*(w*(up-3*dn)-(1-w)*2*p0)
for w in(.005,.006,.007): print(w,"small steps from",int(np.searchsorted(C**2,1/w**2)),"gain of best plain trial at 10,000: %.1f"%max(gain(w,10000,k,c) for k in range(5,200,5) for c in np.linspace(.3*k,.9*k,7)))
