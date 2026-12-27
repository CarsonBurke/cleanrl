# Two acts, both means unknown, drawn N(0,sp^2) afresh for each of 20,000 lives, pay noise 1. What is a remembered mean and count per act worth against logits alone?
# logits only: L += eta (a-p)(Y-mean of all pay so far), constant eta. mean+count (Astra): index m_i + sqrt(2 log(t/n_i)/n_i), softmax at sqrt t, or simply its largest. no doubt term: softmax of sqrt t (m_1-m_0) alone.
# Best possible for long lives (Astra, by hand): loss -> f(0) log^2 N, f(0) = density of the gap at 0 = 1/(2 sqrt(pi) sp).
import sys,numpy as np
sp=float(sys.argv[1]);r=np.random.default_rng(int(100*sp));L,N=20000,65536;mu=(sp*r.standard_normal((2,L))).astype('f4');gap=mu[1]-mu[0];ag=abs(gap);I=np.arange(L)
et=[.03,.1,.2,.4,.8,1.6,3.2];names=['logits only, step %.2f'%e for e in et]+['mean+count, softmax','mean+count, largest','means, no doubt term'];k=len(et);n=k+3
E=np.array(et,'f4')[:,None];l=np.zeros((k,L),'f4');bs=np.zeros((k,L),'f4');m=np.zeros((3,2,L),'f4');c=np.zeros((3,2,L),'f4');R=np.zeros((n,L));out={}
def note(t):out[t]=(R.mean(1),R.std(1)/L**.5,np.median(R,1),np.sort(R,1)[:,-L//100:].sum(1)/R.sum(1))
for t in range(1,N+1):
    p=np.empty((n,L),'f4');p[:k]=1/(1+np.exp(-np.clip(l,-60,60)))
    if t<=2:p[k:]=t-1
    else:
        ix=m.copy();ix[:2]+=np.sqrt(2*np.log(t/c[:2])/c[:2]);d=ix[:,1]-ix[:,0];p[k:]=1/(1+np.exp(-np.clip(t**.5*d,-60,60)));p[k+1]=d[1]>0
    R+=ag*np.where(gap>0,1-p,p);a=r.random(L,dtype='f4')<p;Y=np.where(a,mu[1],mu[0])+r.standard_normal(L,dtype='f4')
    y=Y[:k];l+=E*(a[:k]-p[:k])*(y-bs);bs+=(y-bs)/t
    for j in range(2):
        g=(a[k:]==bool(j));c[:,j]+=g;m[:,j]+=g*(Y[k:]-m[:,j])/np.maximum(c[:,j],1)
    if t in(1024,8192,65536):note(t)
print('means spread %.2f | mean loss at 1,024 / 8,192 / 65,536 turns | long-life best f(0)log^2 N there: %s'%(sp,' '.join('%.1f'%(np.log(t)**2/(2*np.pi**.5*sp)) for t in out)))
for i,nm in enumerate(names):print('   %-24s %s +- %.1f | median %.1f | share of the loss in the worst 1%% of lives %.2f'%(nm,' '.join('%.1f'%out[t][0][i] for t in out),out[N][1][i],out[N][2][i],out[N][3][i]))
