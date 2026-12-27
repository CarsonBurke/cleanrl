# joint_doubt.py's memory with visits that move. Astra's forecast: life loss of the joint draw <= sqrt2 * sum_j (tau+s) sqrt(n_j(N)), tau^2 = s^2+h^2/4, n_j the visits to place j, whatever law the visits follow, and equal to it in the leading term.
import numpy as np
from joint_doubt import info
laws={'even':lambda t:.5,'one place 95%':lambda t:.95,'swinging by age':lambda t:.5+.45*np.sin(3*np.log(t+1)),'towards one place':lambda t:1-.5/(1+t/1e3)**.3}
def life(h,s,N,mu):
    A=[np.eye(4),np.eye(4)];n=np.zeros(2);t=0.;L=0
    while t<N:
        dt=min(max(.01,.004*t),N-t);m=mu(t+dt/2);m=np.array([m,1-m])
        for j in(0,1):S=np.diag(np.linalg.inv(A[j])[:2,:2]);L+=dt*m[j]*S.sum();A[j]=A[j]+dt*m[j]*info(S,h,s)
        n+=dt*m;t+=dt
    return L/np.sqrt(N),np.sqrt(2)*(np.sqrt(s*s+h*h/4)+s)*np.sqrt(n).sum()/np.sqrt(N)
for h,s in((4,1),(20,1),(2,.2)):
    for k,mu in laws.items():print('h %2d s %.1f %-18s'%(h,s,k),' | '.join('N 1e%d: %.2f, forecast %.2f'%((e,)+life(h,s,10**e,mu)) for e in(3,5,8)),flush=True)
