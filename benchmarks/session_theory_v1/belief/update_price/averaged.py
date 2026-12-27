# Best write near a stable root (Astra): K*=S*A'Gam^-1, S*^-1 = (A'Gam^-1A)_ij/((a_i+a_j)/2); needs a matrix inverse over the weights. Cheap stand-in: plain steps that settle much faster than age, and an average of the weights with weight age^-q, wbar += (1-q)/t (w-wbar).
# By hand, untangled direction read at rate t^a: cost over best = (1-q)^2/(a(2-a-2q)), exactly 1 at a=1-q. Tangled: C = A^-1 Gam A^-T, average's scaled spread = C_ij (1-q)^2/(2-2q-(a_i+a_j)/2).
import numpy as np
print('over best, untangled, by rate a:  '+'  '.join('%.2f'%a for a in(.5,.625,.75,.875,.99)))
for q in(0.,.25,.4,.49):print('   q %.2f                          '%q+'  '.join('%.3f'%((1-q)**2/(a*(2-a-2*q))) for a in(.5,.625,.75,.875,.99)))
al=np.array([1.,.5]);m=(al[:,None]+al)/2
def both(C,q=.25):
    S=np.linalg.inv(np.linalg.inv(C)/m);B=C*(1-q)**2/(2-2*q-m);return S,B
print('one free (a=1) and one paid (a=1/2) direction, errors of one row correlated by c, q=1/4: worst direction, average over best')
print('   '+'  '.join('c %.1f: %.3f'%(c,np.linalg.eigvals(np.linalg.solve(*both(np.array([[1,c],[c,1]])))).real.max()) for c in(0,.2,.4,.6,.8,.9)))
def live(A,Gm,L=3000,N=100000,q=.25,seed=0):
    r=np.random.default_rng(seed);R=np.linalg.cholesky(Gm);w=np.zeros((L,2));b=np.zeros((L,2));k=np.zeros((L,2));S=np.linalg.inv((A.T@np.linalg.inv(Gm)@A)/m);K=S@A.T@np.linalg.inv(Gm);t0=50
    for t in range(t0,N+1):
        T=t**(al/2);e=r.standard_normal((L,2))@R.T*T/t**.5
        w+=.15*(-((w*T)@A.T)*T/t+e);b+=(1-q)/t*(w-b)
        psi=-((k*T)@A.T)*T/t+e;k+=(psi/T)@K.T/T
    return S,[np.cov((x*T).T) for x in(k,b,w)]
for nm,A,Gm in(('untangled',np.eye(2),np.eye(2)),('lightly tangled, uneven',np.array([[1.,.3],[-.2,.8]]),np.array([[1.,.2],[.2,1.]])),('heavily tangled',np.array([[1.,.8],[.8,1.]]),np.array([[1.,.8],[.8,1.]]))):
    S,(k,b,w)=live(A,Gm);C=np.linalg.inv(A)@Gm@np.linalg.inv(A).T;B=both(C)[1];o=lambda X:'%.3f, %.3f'%tuple(np.diag(X)/np.diag(S))
    print('%-24s | spread over best (free, paid): best write %s | average %s (foretold %s) | last weights %s'%(nm,o(k),o(b),o(B),o(w)),flush=True)
