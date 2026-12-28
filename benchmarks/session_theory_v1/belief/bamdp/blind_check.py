import numpy as np
r=np.random.default_rng(3);n=1_000_000
C=np.diag([1.,.7,.4]);m=np.array([.3,-.2,.5]);w=np.array([.6,-1.,.4]);G=np.array([[.5,.2,-.1],[.3,-.4,.6]])
def run(name,A,Ad,f,fd,N,a):
    S=A(a)@C@A(a).T+N;Si=np.linalg.inv(S);K=C@A(a).T@Si;T=K@S@K.T;P=C-T;h=1e-6
    def pt(a): S=A(a)@C@A(a).T+N;K=C@A(a).T@np.linalg.inv(S);return S,K,K@S@K.T
    (S1,K1,T1),(S0,K0,T0)=pt(a+h),pt(a-h);Sd,Kd,Td=(S1-S0)/2/h,(K1-K0)/2/h,(T1-T0)/2/h
    xi=r.normal(size=(n,2));L=np.linalg.cholesky(S);e=xi@L.T;Y=f(a)+e;M=m+e@K.T
    def FY(Y,M): return np.stack([-np.sin(Y[:,0])+Y[:,1]/3,Y[:,0]/3],1)+M@G.T
    def FM(Y,M): return Y@G+np.cos(M@w)[:,None]*w+2*M
    y0,m0=f(a)[None],m[None];det=FY(Y,M)@fd(a)+0.3*np.trace(Td)  # value has -.3 tr P
    u=e@Si@Sd/2;q1=det+(u*FY(Y,M)).sum(1)+((e@Kd.T+u@K.T)*FM(Y,M)).sum(1)
    v=e@K.T@Ad(a).T;k=e@Si@Ad(a)@P;assert np.allclose(e@Kd.T+v@K.T,k,atol=1e-4*(1+abs(k).max()))
    q2=det+(v*FY(Y,M)).sum(1)+(k*FM(Y,M)).sum(1);q3=q2-(v@FY(y0,m0)[0])-(k@FM(y0,m0)[0])
    val=lambda a:(lambda S,K,T:(lambda e,Mm:(np.cos((f(a)+e)[:,0])+(f(a)+e)[:,0]*(f(a)+e)[:,1]/3+np.einsum('ni,ij,nj->n',f(a)+e,G,Mm)+np.sin(Mm@w)+(Mm**2).sum(1)-.3*np.trace(C-T)).mean())(xi@np.linalg.cholesky(S).T,m+xi@np.linalg.cholesky(S).T@K.T))(*pt(a))
    fin=(val(a+1e-4)-val(a-1e-4))/2e-4
    print(name,"truth ~%.3f"%fin,"| page: %.3f sd %.2f | simple form: %.3f sd %.2f | less its forecast-point part: %.3f sd %.2f"%(q1.mean(),q1.std(),q2.mean(),q2.std(),q3.mean(),q3.std()))
f=lambda a:np.array([np.sin(a),a*a/2]);fd=lambda a:np.array([np.cos(a),a])
A=lambda a:np.array([[np.cos(a),np.sin(a),.5*a],[a,1.,-np.sin(2*a)]]);Ad=lambda a:np.array([[-np.sin(a),np.cos(a),.5],[1.,0,-2*np.cos(2*a)]])
run("script-like body",A,Ad,f,fd,.09*np.eye(2),.4)
for d in (.3,.03,.003): # one landing number hardly unsure, its direction turning
    A2=lambda a:np.array([[1.,0,0],[a,d,0]]);A2d=lambda a:np.array([[0,0,0],[1.,0,0.]])
    run("thin direction %.3f"%d,A2,A2d,f,fd,1e-8*np.eye(2),.4)
for s in (.3,.03,.003): # tie: Y2=a th + noise s, at the act where the lesson changes fastest
    A3=lambda a:np.array([[1.,0,0],[0,a,0]]);A3d=lambda a:np.array([[0,0,0],[0,1.,0.]])
    run("tie, noise %.3f"%s,A3,A3d,f,fd,np.diag([.01,s*s]),.6*s/.7**.5)
u=np.linspace(0,2,200001);q=(u-1)**2+u*u/(1+u*u);print("pairs: best u %.3f loss %.3f, blind extra %.3f"%(u[q.argmin()],q.min(),.5-q.min()))
