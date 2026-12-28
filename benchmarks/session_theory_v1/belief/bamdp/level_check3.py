"""Settled, fresh draws c=1, longer lives and smaller start: does the finite-life gap to the long-life factor close?"""
import re,numpy as np
src=open(__file__.replace('level_check3','level_check')).read();exec(src[:src.index('w=5e-4;')])
for rho in(.1,1.):
    for T,n in((4000,500),(40000,400)):
        p0=.5;v=1+rho;a,b=life('fresh','joint',rho,0.,T,p0,n=n)
        print(rho,T,'%.3f +- %.3f'%(a*T/2/T**.5,b*T/2/T**.5),'finite-T %.3f limit %.3f'%(v*(np.sqrt(1/p0**2+2*T/v)-1/p0)/T**.5,(2*v)**.5),round(time.time()-t0),flush=True)
