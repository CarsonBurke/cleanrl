# Astra's two places: act u in R^2, next place y=1 with chance l_j + b_j tanh u1, pay Y = rho + h j - h p_j(u) - |u-th_j|^2/2 + noise s. Unknown: th_j, l_j, b_j (rho left out). Expected rows, small spread, evenly visited.
# Spread = actor block of the joint doubt (fresh draw), against the actor's doubt alone, and the best fixed ratio of the two acts' spread at the derived size. Printed: life loss over sqrt N at N = 1e5.
import numpy as np
def info(S,h,s):
    x,z=S;v=.25;F=np.zeros((4,4)) # th1, th2, level, slope at one place, a turn there
    F[0,0]=x/s**2;F[1,1]=z/s**2;F[0,3]=F[3,0]=-h*x/s**2;F[3,3]=x*(1/v+h*h/s**2);F[2,2]=1/v+h*h/s**2;return F
def life(rule,h,s,N,c=1.,ratio=1.):
    A=np.eye(4);t=0.;L=0
    while t<N:
        dt=min(max(.02,.01*t),N-t);P=np.linalg.inv(A)[:2,:2]
        if rule=='joint':S=np.diag(P)
        elif rule=='actor':S=1/np.diag(A)[:2]
        else:
            k=c*s/np.sqrt(t+1);S=np.array([k*np.sqrt(ratio),k/np.sqrt(ratio)])
        L+=dt*.5*(np.trace(P)+S.sum());A=A+.5*dt*info(S,h,s);t+=dt
    return L/np.sqrt(N)
if __name__=='__main__':
    print('  h   s | joint draw | actor-only draw | best even spread | best ratio and size (ratio; asked for sqrt(1+h^2/4s^2))')
    for h,s in((0,1),(1,1),(4,1),(20,1),(2,.2)):
        N=1e5;cs=np.geomspace(.25,12,28);ev=min(life('f',h,s,N,c) for c in cs);b=min((life('f',h,s,N,c,r),r) for c in cs[::2] for r in np.geomspace(1,30,16))
        print('%4.1f %.1f | %.2f | %.2f | %.2f | %.2f (%.1f; %.1f)'%(h,s,life('joint',h,s,N),life('actor',h,s,N),ev,b[0],b[1],np.sqrt(1+h*h/4/s/s)),flush=True)
