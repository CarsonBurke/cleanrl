# worth_steady.py gets stuck: what is avoided from doubt is never counted as worth knowing. Here whole steady ways of living p are compared, each with its OWN fall of doubt over as many turns as lived: L(p) = mean over j<t of c_p + tr H_p (J + j F_p)^-1.
# The critic only proposes: greedy for the price at the present way, then at each proposal's own price ('through'); 'near' uses the present way's price only. A proposal is kept if L is less.
import numpy as np,sys
here=__file__.rsplit('/',1)[0];src=open(here+'/worth_steady.py').read();exec(src[:src.rindex("g=np.random.default_rng(int(sys.argv[1]))")])
def ways(T,f,c,H,J0,marks,through):
    K,A=c.shape;x=np.zeros(K);x[0]=1;J=J0.copy();tot=0;out=[];al=np.eye(A)[c.argmin(1)];V=np.zeros(K);I=np.eye(K)
    def judge(al,t):
        M=np.einsum('ka,kaj->kj',al,T);r=np.linalg.solve((I-.999*M).T,.001*x);w=r[:,None]*al;F=np.einsum('ka,kai,kaj->ij',w,f,f);Hp=np.einsum('k,kij->ij',r,H)
        ed=np.unique(np.round(np.r_[0,1,2,3,np.geomspace(4,t,8)]).astype(int)) if t>4 else np.arange(t+1);mid=(ed[:-1]+ed[1:]-1)/2.;ln=np.diff(ed)/t
        P=np.linalg.inv(J+mid[:,None,None]*F);return (w*c).sum()+np.einsum('j,jab,ba',ln,P,Hp),np.einsum('j,jab->ab',ln,P),np.einsum('j,jab->ab',ln*mid,P@Hp@P)
    for t in range(1,max(marks)+1):
        L,a,b=judge(al,t);bz=(L,al);p=(a,b)
        for k in range(5 if through else 1):
            R=-c-np.einsum('kij,ji->k',H,p[0])[:,None]+np.einsum('ij,kai,kaj->ka',p[1],f,f);pi,V=steady(T,R,V);new=np.eye(A)[pi];L2,a,b=judge(new,t);p=(a,b)
            if L2<bz[0]:bz=(L2,new)
            for e in(.5,.2,.05):
                q=al+e*(new-al);L3=judge(q,t)[0]
                if L3<bz[0]:bz=(L3,q)
        al=bz[1];m=x[:,None]*al;P=np.linalg.inv(J);Hx=np.einsum('k,kij->ij',x,H);tot+=(m*c).sum()+np.trace(Hx@P);J=J+np.einsum('ka,kai,kaj->ij',m,f,f);x=np.einsum('ka,kaj->j',m,T)
        if t in marks:out.append(tot)
    return np.array(out)
if __name__=='__main__':
    g=np.random.default_rng(int(sys.argv[1]));marks=[15,40,100,600];K,A,d=8,3,4;run=int(sys.argv[3])
    for r in range(run+1):
        T,f,c,_=body(g,K,A,d,float(sys.argv[2]));G=g.normal(size=(K,d,2))*g.choice([.3,1.5],size=(K,1,1));H=G@G.transpose(0,2,1);J0=np.eye(d)
        for s in range(8):g.normal(size=(K,A)),g.normal(size=(K,1))
    b=np.array([descend(T,f,c,H,J0,law(T,best(T,np.tile(-c,(N,1,1)),N)[0],N,K,A),150)[0] for N in marks[:3]]);show=lambda v:' '.join('%.2f'%z for z in v[:3]/b)+' (600: %.0f)'%v[3]
    print('dear %s | over the best at 15, 40, 100 (loss at 600) | worth from lived places '%sys.argv[2]+show(life(T,f,c,H,J0,marks,'both'))+' | near '+show(ways(T,f,c,H,J0,marks,False))+' | through '+show(ways(T,f,c,H,J0,marks,True)),flush=True)
