# Act spread bought by the whole life. Hill at place j: pay = -|m+a-J_j th|^2_{H_j}/2 + noise s, shared weights th in R^p, d acts, bends known, places drawn evenly.
# The squared error in a reading is given its mean and spread under the learner's own doubt.
# By hand: spread Sigma_j = alpha H_j^-1 costs d alpha/2 a turn and leaves error loss p s^2/(2 sum alpha); of all schedules sum alpha = c sqrt t the best is alpha_t = s sqrt(p/(2 d t)), life loss s sqrt(2 p d N).
import numpy as np,sys
seed=int(sys.argv[1]);rg=np.random.default_rng(seed);p,d,n,B,N,s=12,3,8,150,10000,1.
def world(hard):
    J=rg.normal(size=(n,d,p));H=[]
    for j in range(n):
        q=np.linalg.qr(rg.normal(size=(d,d)))[0];H.append(q@np.diag(10**rg.uniform(-hard,hard,d))@q.T)
    return .5*J/np.sqrt(p),np.array(H)
def life(J,H,sched,shape):
    K=np.einsum('jab,jbc->jac',H,J);G=np.einsum('jab,jac->bc',J,K)/n;G_=np.einsum('jab,jac->jbc',J,K);ev=[np.linalg.eigh(h) for h in H];Hr=np.array([v@np.diag(e**-.5)@v.T for e,v in ev])
    lev=np.einsum('jab,bc,jdc->jad',J,np.linalg.inv(G),J) # J G^-1 J'
    if shape=='bend':S=Hr
    elif shape=='even':S=np.repeat(np.eye(d)[None],n,0)
    c=np.einsum('jab,jbc,jdc,jda->',H,S,S,np.repeat(np.eye(d)[None],n,0))/n;S=S*np.sqrt(d/c) # same cost d alpha/2 on average
    R=np.random.default_rng(seed+1);th=R.normal(size=(B,p));w=np.zeros((B,p));P=np.repeat(np.eye(p)[None],B,0);loss=np.zeros(B);out=[]
    for t in range(1,N+1):
        j=R.integers(n,size=B);al=sched(t);a=np.sqrt(al)*np.einsum('bxy,by->bx',S[j],R.normal(size=(B,d)));e=np.einsum('bxy,by->bx',J[j],w-th);u=e+a
        pay=-.5*np.einsum('bx,bxy,by->b',u,H[j],u);loss-=pay
        z=pay+s*R.normal(size=B)+.5*np.einsum('bx,bxy,by->b',a,H[j],a);GP=np.einsum('bxy,byz->bxz',G_[j],P);z+=.5*np.trace(GP,axis1=1,axis2=2);v=s*s+.5*np.einsum('bxy,byx->b',GP,GP);k=np.einsum('bx,bxy->by',a,K[j]) # reading: k.(th-w) - e'He/2
        Pk=np.einsum('bxy,by->bx',P,k);g=Pk/(v+(k*Pk).sum(1))[:,None];w=w+g*z[:,None];P-=g[:,:,None]*Pk[:,None]
        if t in(2000,N):out.append(loss.mean()/(s*np.sqrt(2*p*d*t)))
    return out,loss.std()/B**.5/(s*np.sqrt(2*p*d*N))
base=lambda c:(lambda t:c*s*np.sqrt(p/(2*d*(t+10))))
for hard in(0.,1.):
    J,H=world(hard);print('world %d, bends spread over 10^+-%d; life loss over s sqrt(2pdN) at 2,000 and 10,000 turns'%(seed,hard))
    for nm,sc,sh in[('x%.2g, by bend'%c,base(c),'bend') for c in(.25,.5,1,2,4)]+[('x1, even',base(1),'even'),('fixed at its value at 10,000',lambda t:s*np.sqrt(p/(2*d*N)),'bend'),('fixed at its value at 1,000',lambda t:s*np.sqrt(p/(2*d*1000)),'bend')]:
        o,e=life(J,H,sc,sh);print('   %-30s %.2f %.2f (+-%.2f)'%(nm,*o,e),flush=True)
