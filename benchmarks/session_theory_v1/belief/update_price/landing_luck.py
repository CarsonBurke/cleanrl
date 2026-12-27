# joint_doubt.py's two places. Can the actor keep only its own doubt if each row is counted by the residual of a critic of (place, act), whose spread is tau^2 = s^2 + var(value of the next place)? Against the joint draw. The joint doubt is what the world grants; the learner draws from its own count.
import numpy as np
from joint_doubt import info
def life(rule,h,s,N):
    A=np.eye(4);own=np.ones(2);t=0.;L=0;tau2=s*s+h*h/4
    while t<N:
        dt=min(max(.01,.004*t),N-t);P=np.diag(np.linalg.inv(A)[:2,:2])
        S=P if rule=='joint' else 1/own
        L+=dt*.5*(P.sum()+S.sum());A=A+.5*dt*info(S,h,s);own=own+.5*dt*S/{'joint':1,'tau':tau2,'s':s*s}[rule];t+=dt
    return L/np.sqrt(N)
print('life loss over sqrt N: joint draw | own doubt, rows over tau^2 | own doubt, rows over s^2')
for h,s in((1,1),(4,1),(20,1),(2,.2)):
    for N in(1e3,1e5,1e7):print('h %2d s %.1f N %.0e: '%(h,s,N)+' | '.join('%.2f'%life(r,h,s,N) for r in('joint','tau','s')),flush=True)
