# States without a life length: one steady (mean pay per turn) critic fed  -c - tr(H_s P) + t s(phi),  s = phi'P H- P phi/(1+phi'P phi), t the turns lived, P the doubt now, H- the mean exposure lived. Astra's shift identity: on a steady life a row is on average worth tr(HP) now less tr(HP) later, however rows hang together.
# Bodies of worth_place.py (law known to the critic). One life, judged at several ages against the best plan for a life of just that length.
import numpy as np,sys
here=__file__.rsplit('/',1)[0];src=open(here+'/worth_place.py').read().replace('/var/tmp/oab/leak',here);exec(src[:src.rindex("g=np.random.default_rng(int")])
def steady(T,R,V):                                            # mean-pay critic, kept from turn to turn
    for _ in range(400):
        Q=R+.5*(T@V)+.5*V[:,None];W=Q.max(1);W=W-W[0]
        if abs(W-V).max()<1e-7*(1+abs(W).max()):break
        V=W
    return (R+T@V).argmax(1),V
def life(T,f,c,H,J0,marks,kind):
    K,A=c.shape;x=np.zeros(K);x[0]=1;J=J0.copy();tot=0;V=np.zeros(K);Hs=np.zeros_like(J0);out=[]
    for t in range(1,max(marks)+1):
        P=np.linalg.inv(J);Hx=np.einsum('k,kij->ij',x,H);Hs+=Hx;Hb=Hs/t if t>1 else H.mean(0);fP=f@P;s=np.einsum('kai,ij,kaj->ka',fP,Hb,fP)/(1+(fP*f).sum(2));e=np.einsum('kij,ji->k',H,P)[:,None]
        R=-c-(e if kind in('both','cost') else 0)+(t*s if kind in('both','tell') else 0);pi,V=steady(T,R,V);m=np.zeros((K,A));m[np.arange(K),pi]=x
        tot+=(m*c).sum()+np.trace(Hx@P);J=J+np.einsum('ka,kai,kaj->ij',m,f,f);x=np.einsum('ka,kaj->j',m,T)
        if t in marks:out.append(tot)
    return np.array(out)
g=np.random.default_rng(int(sys.argv[1]));marks=[15,40,100];K,A,d=8,3,4
for r in range(3):
    T,f,c,_=body(g,K,A,d,float(sys.argv[2]));G=g.normal(size=(K,d,2))*g.choice([.3,1.5],size=(K,1,1));H=G@G.transpose(0,2,1);J0=np.eye(d)
    for s in range(8):g.normal(size=(K,A)),g.normal(size=(K,1))
    b=np.array([descend(T,f,c,H,J0,law(T,best(T,np.tile(-c,(N,1,1)),N)[0],N,K,A),150)[0] for N in marks]);known=np.array([forward(T,f,c,H,J0,N,'both') for N in marks])/b
    res={k:life(T,f,c,H,J0,marks,k)/b for k in('none','cost','tell','both')};far=life(T,f,c,H,J0,[100,400,1600],'both')
    print('dear %s | over the best at age 15, 40, 100 | '%sys.argv[2]+' | '.join(k+' '+' '.join('%.2f'%z for z in v) for k,v in res.items())+' | told the length '+' '.join('%.2f'%z for z in known)+' | loss at 100, 400, 1600: '+' '.join('%.0f'%z for z in far),flush=True)
