"""Item 216. Astra's two groups: old p = 1/2, new p = 3/4 opening late and met with chance eps = M^-1/2; both start at
1/2; fair tries. Summed (q_g - p_g)^2 of the group met, units k^2/4. Each rule gets its best constant IN HINDSIGHT.
Step on a try of group g: sgd a; adam (b1 .9 or 0, b2 .999, every parameter stepped each question as in a net);
adagrad a/sqrt(sum of squares); count 1/(m+3), no constant to pick. Slope = power of M between the last two sizes."""
import numpy as np, sys, time
t0=time.time(); R=200; A=np.geomspace(1e-5,.3,16); P=np.array([.5,.75]); Ms=(1000,8000,64000)
def run(M,rule):
    rng=np.random.default_rng(1); eps=M**-.5; a=A[:,None] if rule!='count' else np.ones((1,1)); K=len(a)
    q=np.full((K,R,2),.5); m=np.zeros((K,R,2)); v=np.zeros((K,R,2)); n=np.zeros((R,2)); cost=np.zeros((K,2)); r=np.arange(R)
    b1=.9 if rule=='adam' else 0.; ad=rule in('adam','adam b1=0'); I=np.eye(2)
    for t in range(1,M+1):
        g=(rng.random(R)<eps).astype(int); e=q[:,r,g]-P[g]; cost[:,0]+=(e*e*(g==0)).mean(1); cost[:,1]+=(e*e*(g==1)).mean(1)
        on=rng.random(R)<.5; y=rng.random(R)<P[g]; G=(I[g]*on[:,None])[None]*(q-y[None,:,None])
        if rule=='sgd': q-=a[...,None]*G
        elif rule=='count': q-=G/(n+3); n+=I[g]*on[:,None]
        elif rule=='adagrad': v+=G*G; q-=a[...,None]*G/np.sqrt(v+1e-12)
        else:
            m=b1*m+(1-b1)*G; v=.999*v+.001*G*G; q-=a[...,None]*(m/(1-b1**t if b1 else 1))/(np.sqrt(v/(1-.999**t))+1e-8)
    c=cost.sum(1); k=c.argmin(); return c[k],cost[k],(A[k] if rule!='count' else None)
for rule in sys.argv[1:] or ('sgd','adam','adam b1=0','adagrad','count'):
    o=[run(M,rule) for M in Ms]; c=[x[0] for x in o]
    print(f"{rule:10s}",' '.join(f"M={M}: {x[0]:7.2f} (old {x[1][0]:.2f} new {x[1][1]:.2f}, a {x[2] and round(float(x[2]),4)})" for M,x in zip(Ms,o)),f"| power {np.log(c[2]/c[1])/np.log(8):.2f} | {time.time()-t0:.0f}s",flush=True)
