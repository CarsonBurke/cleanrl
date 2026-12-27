# Continuous acts u=m+sigma xi, d=6, pay -h|u|^2/2 + noise, m += eta (xi/sigma)(pay-b). Is there a trap as with two acts?
# By hand, b = pay at m: mean-square factor of m a turn is 1-2 eta h+(d+2)eta^2h^2: mean loss settles only if eta h < 2/(d+2) = .25, whatever sigma and noise; settled E|m|^2 = d eta^2 [s^2/sigma^2 + h^2 sigma^2 (d+2)(d+4)/4]/(2 eta h-(d+2) eta^2h^2).
# Also b = running mean of pay at rate k (as a critic has), which is late when m moves. Start |m| = 1. 2,000 lives, 4,000 turns, h=1. Args: act noise, then baseline rates (0 = exact).
import sys,numpy as np
r=np.random.default_rng(0);L,N,d,h=2000,4000,6,1.
for sg,s in((float(sys.argv[1]),.1),):
    print('act noise %.2f, pay noise %.2f'%(sg,s))
    for late in map(float,sys.argv[2:]):
        for e in(.003,.01,.03,.06,.1,.2,.24,.3):
            m=np.zeros((L,d),'f4');m[:,0]=1;b=-h*(m**2).sum(1)/2-h*sg*sg*d/2;q=[]
            with np.errstate(all='ignore'):
                for t in range(N):
                    x=r.standard_normal((L,d),dtype='f4');u=m+sg*x;y=-h*(u*u).sum(1)/2+s*r.standard_normal(L,dtype='f4');base=b if late else -h*(m*m).sum(1)/2
                    m=m+e/sg*(y-base)[:,None]*x;b=b+late*(y-b)
                    if t>=N-500 and t%25==0:q.append((m*m).sum(1))
                q=np.array(q);bad=~(np.isfinite(q[-1])&(q[-1]<1e4));f=q[:,~bad] if not bad.all() else np.full((1,1),np.nan)
            den=2*e*h-(d+2)*(e*h)**2;fo=d*e*e*(s*s/sg**2+h*h*sg*sg*(d+2)*(d+4)/4)/den if den>0 else np.inf
            print('   %-18s eta h %.3f | |m|^2 settled: mean %.3g (foretold %s) median %.3g | lives flown off %.3f'%('baseline rate %.2f'%late if late else 'exact baseline',e*h,f.mean(),'%.3g'%fo if not late else '-',np.median(f),bad.mean()),flush=True)
