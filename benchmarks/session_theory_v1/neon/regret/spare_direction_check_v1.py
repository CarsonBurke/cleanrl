"""Astra's stream: U,V seen, cut to memory, U scored (noisy) and shown, Z seen, cut to one number, (bV,cZ)
scored. The second cut is solved exactly; the first writer climbs by exact slope. First memory: one number,
or one number plus a second one read through noise lam (0 = free), lam then raised until it is gone.
Also Astra's stationary y' = y/8 + y_/2 + e with W = y + aW: where do climbs end?"""
import numpy as np
def saved(x,lam,b,c):
    M=x.reshape(2,2); M=M/np.linalg.norm(M,axis=1,keepdims=True)
    S=M@M.T+np.diag([1e-9,lam]); pU=M[:,0]; first=pU@np.linalg.solve(S+1e-9*np.eye(2),pU)
    G=np.zeros((4,4)); G[:2,:2]=S+1e-9*np.eye(2); G[2,:2]=G[:2,2]=pU; G[2,2]=2; G[3,3]=1
    C=np.array([[b*M[0,1],0],[b*M[1,1],0],[0,0],[0,c]])
    return first+np.linalg.eigvalsh(C.T@np.linalg.solve(G,C))[-1]
def climb(x,f,n,lr=.05,h=1e-5):
    for _ in range(n): x=x+lr*np.array([(f(x+h*e)-f(x-h*e))/(2*h) for e in np.eye(4)])
    return x
rng=np.random.default_rng(1); BIG=1e7
for b in (1.6,2.,3.):
    c=1.; best=max(b*b,1+c*c); A=[];B=[]
    for i in range(30):
        x=rng.normal(size=4); f=lambda l:(lambda z:saved(z,l,b,c))
        A.append(f(BIG)(climb(x,f(BIG),300)))
        z=x
        for l in (0,.1,.3,1,3,10,100,BIG): z=climb(z,f(l),60)
        B.append(f(BIG)(z))
    A,B=np.array(A),np.array(B)
    print(f"b={b}: best {best:.2f} | one number: reaches best {(A>best-.05).mean():.2f}, lowest {A.min():.2f} | spare then squeezed: reaches best {(B>best-.05).mean():.2f}, lowest {B.min():.2f}")
F=lambda a:(.25+a/2)/(1-a/8-a*a/2); G=lambda a:F(a)**2*(1-a*a)/(1+2*a*F(a))
g=np.linspace(-.999,.999,200001); v=G(g); loc=[i for i in range(1,len(g)-1) if v[i]>v[i-1] and v[i]>v[i+1]]
print("stationary: local bests (a, saved):",[(round(g[i],3),round(v[i],4)) for i in loc],"of at most",19/64)
