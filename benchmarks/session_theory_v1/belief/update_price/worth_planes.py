# The critic with the memory in its state. For a held guess the least loss to come V_n(z,P) is concave and rising in the doubt P (Astra): the lowest of planes a + tr(D P), D >= 0, each one course with its later writes in it. A plane is bettered where one stands: P+ <= (I-KX)P(I-KX)' + KK', equal at K = PX'/(1+XPX').
# Every plane is a true ceiling, so the value at the start is a certified ceiling on the best loss when each route keeps its OWN doubt. Lived routes in the known small bodies of worth_place.py; the rule of worth_steady.py lived on the same kind of routes.
import numpy as np,sys
here=__file__.rsplit('/',1)[0];src=open(here+'/worth_steady.py').read();exec(src[:src.rindex("g=np.random.default_rng(int(sys.argv[1]))")])
def planes(T,f,c,H,J0,N,rounds,rg):                             # every place is bettered at the doubt met on the route
    K,A=c.shape;d=J0.shape[0];I=np.eye(d);cap=rounds+1;a_=np.full((N+1,K,cap),1e18);D_=np.zeros((N+1,K,cap,d*d));a_[N]=0;k0=c.argmin(1);kk=np.arange(K)
    for t in range(N-1,-1,-1):a_[t,:,0]=c[kk,k0]+T[kk,k0]@a_[t+1,:,0];D_[t,:,0]=H.reshape(K,-1)+T[kk,k0]@D_[t+1,:,0]
    P0=np.linalg.inv(J0);top=[]
    def look(t,P,n):
        g_=f@P;k=g_/(1+(g_*f).sum(2))[...,None];P1=P-np.einsum('zui,zuj->zuij',k,g_);v=a_[t+1,:,:n]+np.einsum('yix,zux->zuyi',D_[t+1,:,:n],P1.reshape(K,A,-1),optimize=True);i=v.argmin(3);val=c+np.einsum('zuy,zuy->zu',T,v.min(3));return val.argmin(1),i,k,P1
    for r in range(rounds):
        n=r+1;z,P=0,P0;R=[]
        for t in range(N):
            R.append(P);u,i,k,P1=look(t,P,n);z,P=rg.choice(K,p=T[z,u[z]]),P1[z,u[z]]
        for t in range(N-1,-1,-1):
            u,i,k,P1=look(t,R[t],n+(t+1<N));i=i[kk,u];tt=T[kk,u];Db=np.einsum('zy,zyx->zx',tt,D_[t+1][kk[None],i]).reshape(K,d,d);k=k[kk,u];M=I-np.einsum('zi,zj->zij',k,f[kk,u])
            a_[t,:,n]=c[kk,u]+(tt*a_[t+1][kk[None],i]).sum(1)+np.einsum('zi,zij,zj->z',k,Db,k);D_[t,:,n]=(H+M.transpose(0,2,1)@Db@M).reshape(K,-1)
        top.append((a_[0,0,:n+1]+D_[0,0,:n+1]@P0.ravel()).min())
    return top,None
def route(T,f,c,H,J0,N,rg):
    K,A=c.shape;z=0;J=J0.copy();V=np.zeros(K);Hs=0*J0;tot=0
    for t in range(1,N+1):
        P=np.linalg.inv(J);Hs=Hs+H[z];Hb=Hs/t if t>1 else H.mean(0);fP=f@P;s=np.einsum('kai,ij,kaj->ka',fP,Hb,fP)/(1+(fP*f).sum(2));e=np.einsum('kij,ji->k',H,P);pi,V=steady(T,-c-e[:,None]+t*s,V);u=pi[z];tot+=c[z,u]+e[z];J=J+np.outer(f[z,u],f[z,u]);z=rg.choice(K,p=T[z,u])
    return tot
if __name__=='__main__':
    g=np.random.default_rng(int(sys.argv[1]));N=100;K,A,d=8,3,4;run=int(sys.argv[3])
    for r in range(run+1):
        T,f,c,_=body(g,K,A,d,float(sys.argv[2]));G=g.normal(size=(K,d,2))*g.choice([.3,1.5],size=(K,1,1));H=G@G.transpose(0,2,1);J0=np.eye(d)
        for s in range(8):g.normal(size=(K,A)),g.normal(size=(K,1))
    flow_=descend(T,f,c,H,J0,law(T,best(T,np.tile(-c,(N,1,1)),N)[0],N,K,A),150)[0];rg=np.random.default_rng(1);top,cnt=planes(T,f,c,H,J0,N,int(sys.argv[4]),rg);x=np.array([route(T,f,c,H,J0,N,rg) for _ in range(12)])
    print('body %s.%d | planes: ceiling after 1, 3, 10, 30, all lives %s | best with doubt averaged over routes %.1f | rule without a life length, on routes %.1f +- %.1f'%(sys.argv[1],run,' '.join('%.1f'%top[min(i,len(top)-1)] for i in(0,2,9,29,10**6)),flow_,x.mean(),x.std()/12**.5),flush=True)
