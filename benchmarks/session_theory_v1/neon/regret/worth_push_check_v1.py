# exact worth of the mean body after each lived row: full re-solve, Astra's rank-one step, and recursive least-squares TD (LSTD), 300 rows, d=6, gauge fixed by A=I-P regular (contracting body)
import numpy as np
r=np.random.default_rng(1); d=6; P=r.standard_normal((d,d)); P*=.8/np.linalg.norm(P,2); q=r.standard_normal(d)
C=np.eye(d); M=np.zeros((d,d+1)); w=np.zeros(d); K=np.eye(d); wl=np.zeros(d); e1=e2=0      # K = inverse LSTD matrix, prior body: next=0
for t in range(300):
    x=r.standard_normal(d); n=P.T@x+.3*r.standard_normal(d); pay=q@x+.3*r.standard_normal()
    b=pay-M[:,0]@x; z=n-M[:,1:].T@x; A=np.eye(d)-M[:,1:]; g=C@x/(1+x@C@x); y=np.linalg.solve(A,g)
    w=w+y*(b+z@w)/(1-z@y)
    td=pay+wl@n-wl@x; h=K@x; wl=wl+h*td/(1+(x-n)@h); K=K-np.outer(h,(x-n)@K)/(1+(x-n)@h)
    M+=np.outer(g,np.r_[b,z]); C-=np.outer(C@x,C@x)/(1+x@C@x)
    s=np.linalg.solve(np.eye(d)-M[:,1:],M[:,0]); e1=max(e1,abs(s-w).max()); e2=max(e2,abs(s-wl).max())
print('largest gap to full solve: rank-one step %.1e, recursive LSTD %.1e'%(e1,e2),' error to true worth %.3f'%abs(w-np.linalg.solve(np.eye(d)-P,q)).max())
