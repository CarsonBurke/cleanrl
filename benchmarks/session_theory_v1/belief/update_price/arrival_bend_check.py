# Astra's bend of settled pay along a move of the weights, on a small nonlinear body of known law with a 3-phase cycle, against differences of the settled pay itself.
# -J'' = mean_i[ -d'Q_aa d - q'j - 2 c'xi ], c = d/dx [Q_a(x,mu(x)) . d(x)], xi' = A xi + B d periodic; Q old average-pay values.
import torch
from torch.autograd.functional import jacobian as jac, hessian as hes
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
def body(seed):
    g=torch.Generator().manual_seed(seed);R=lambda *s:torch.randn(*s,generator=g);L=3
    M=.25*R(L,2,2);N=.6*R(L,2,1);W=.3*R(L,2,2);b=R(L,2);K=.4*R(L,1,2);k0=.3*R(L,1);D=R(L,1,2);d0=R(L,1);E_=R(L,1,2);u=R(L,2);w=R(L,1)
    F=lambda i,x,a:M[i]@x+N[i]@a+.3*torch.tanh(W[i]@x+b[i]+(N[i]@a)**2)
    r=lambda i,x,a:torch.sin(u[i]@x)+w[i]@a-.5*(a@a)+.4*x[0]*a[0]-.1*x@x
    mu=lambda i,x,e:K[i]@x+k0[i]+e*(D[i]@x+d0[i])+.5*e*e*(E_[i]@torch.sin(x))
    def J(e,n=400):
        x=torch.zeros(2);o=0
        for t in range(3*n):
            i=t%L;a=mu(i,x,e)
            if t>=3*n-3:o=o+r(i,x,a)/3
            x=F(i,x,a)
        return o,x
    rho,x0=J(0.)
    def Q(i,x,a,H=360):
        o=r(i,x,a)-rho;x=F(i,x,a)
        for t in range(1,H-i):                                    # to the same phase each time
            k=(i+t)%L;o=o+r(k,x,mu(k,x,0.))-rho;x=F(k,x,mu(k,x,0.))
        return o
    xs=[x0]
    for i in range(2):xs.append(F(i,xs[-1],mu(i,xs[-1],0.)))
    A=[];Bd=[];T=[];C=[]
    for i,x in enumerate(xs):
        a=mu(i,x,0.);d=D[i]@x+d0[i];j=E_[i]@torch.sin(x);A.append(jac(lambda y:F(i,y,mu(i,y,0.)),x));Bd.append(jac(lambda q:F(i,x,q),a)@d)
        qa=lambda y,cg=True:torch.autograd.grad(Q(i,y,(a_:=mu(i,y,0.))),a_,create_graph=cg)[0]
        def g(y):
            y=y if y.requires_grad else y.clone().requires_grad_(True);return (qa(y)*(D[i]@y+d0[i])).sum()
        y=x.clone().requires_grad_(True);C.append(torch.autograd.grad(g(y),y)[0]);T.append((-d@hes(lambda q:Q(i,x,q),a)@d-qa(y).detach()@j).item())
    I=torch.eye(2);xi=torch.linalg.solve(I-A[2]@A[1]@A[0],A[2]@A[1]@Bd[0]+A[2]@Bd[1]+Bd[2]);S=0
    for i in range(3):S+=-2*(C[i]@xi).item();xi=A[i]@xi+Bd[i]
    h=1e-3;fd=-(J(h)[0]-2*J(0.)[0]+J(-h)[0])/h/h
    print('body %d: critic+actor bend at the places %.5f, places moving %.5f, sum %.5f | true %.5f'%(seed,sum(T)/3,S/3,(sum(T)+S)/3,fd))
for s in range(6):body(s)
