# What one write is worth to the whole life, for ANY rule of writing (Astra): compare the writer w with a shadow that declined that one write; both then write on the same acts and landings.
#   G = E[(1 - rho)(R - base) + rho G'],  rho = chance of the act under the shadow over that under w.   To second order in the size of the declined write:  U = E[l (R - base) + U'],  C = E[h (R - base) + 2 l U' + C'],  l = -rho', h = rho''.
# Checked by listing every life: 2 places, 2 acts, 2 pays, a made-up non-Bayesian learner (nonlinear write, decaying gain), N turns. No sampling.
import numpy as np
from functools import lru_cache
rng=np.random.default_rng(0);worst=[0,0,0,0];shows=[]
for trial in range(20):
    PZ=rng.uniform(.05,.95,(2,2));PR=rng.uniform(.05,.95,(2,2));F=rng.normal(size=(2,2,2));N=5;gain=rng.uniform(.3,1.2)
    p1=lambda w,z:1/(1+np.exp(-(F[z,1]-F[z,0])@w[:2]))                                   # chance of act 1
    def write(w,z,a,r,t):                                       # state: 2 weights, 1 trace
        f=F[z,a];e=np.tanh(r-f@w[:2]-.3*w[2]);return np.array([*(w[:2]+gain/(t+1)**.5*e*f*(1+.2*w[2])),.8*w[2]+.2*r])
    def V(w,z,t):                                               # true worth of the learner to its death
        if t==N:return 0.
        s=0
        for a in(0,1):
            pa=p1(w,z) if a else 1-p1(w,z)
            for r in(0,1):
                for y in(0,1):s+=pa*(PR[z,a] if r else 1-PR[z,a])*(PZ[z,a] if y else 1-PZ[z,a])*(r+V(write(w,z,a,r,t),y,t+1))
        return s
    def G(w,x,z,t):
        if t==N:return 0.
        s=0;b=.37
        for a in(0,1):
            pa,qa=(p1(w,z),p1(x,z)) if a else (1-p1(w,z),1-p1(x,z));rho=qa/pa
            for r in(0,1):
                for y in(0,1):
                    w2,x2=write(w,z,a,r,t),write(x,z,a,r,t);s+=pa*(PR[z,a] if r else 1-PR[z,a])*(PZ[z,a] if y else 1-PZ[z,a])*((1-rho)*(r+V(w2,y,t+1)-b)+rho*G(w2,x2,y,t+1))
        return s
    def UC(w,W,z,t):                                            # W(alpha): shadow writer, carried whole
        if t==N:return 0.,0.
        u=c=0.;e=2e-3;b=.37
        for a in(0,1):
            P=lambda al:(p1(W(al),z) if a else 1-p1(W(al),z));pa=P(0.);l=-(P(e)-P(-e))/(2*e)/pa;h=(P(e)-2*pa+P(-e))/e**2/pa
            for r in(0,1):
                for y in(0,1):
                    k=pa*(PR[z,a] if r else 1-PR[z,a])*(PZ[z,a] if y else 1-PZ[z,a]);w2=write(w,z,a,r,t);u2,c2=UC(w2,(lambda al,a=a,r=r:write(W(al),z,a,r,t)),y,t+1);R=r+V(w2,y,t+1)-b;u+=k*(l*R+u2);c+=k*(h*R+2*l*u2+c2)
        return u,c
    w=rng.normal(size=3);d=rng.normal(size=3)*.8;z=0;N=5;true=V(w,z,0)-V(w-d,z,0);g=G(w,w-d,z,0);worst[0]=max(worst[0],abs(g-true))
    N=3;u,c=UC(w,lambda al:w-al*d,z,0);e=.02;v=lambda al:V(w,z,0)-V(w-al*d,z,0);worst[1]=max(worst[1],abs(u-(v(e)-v(-e))/(2*e)));worst[2]=max(worst[2],abs(-c-(v(e)+v(-e))/e**2));shows.append((v(1.),u,u-c/2,c))
s=np.array(shows);print('20 made-up learners | largest error of G over lives of 5 turns %.1e | of U %.1e, of C %.1e (lives of 3)'%tuple(worst[:3]))
print('whole write, true worth against first order / second order: mean error %.4f / %.4f, mean size %.4f | bend C below nought in %d of 20'%(abs(s[:,0]-s[:,1]).mean(),abs(s[:,0]-s[:,2]).mean(),abs(s[:,0]).mean(),(s[:,3]<0).sum()))
