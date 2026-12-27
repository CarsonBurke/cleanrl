# One place, two acts, pay N(0,1) or N(gap,1), logit L += eta (a-p) Y (baseline = pay of the worse act). Astra: every constant eta has loss ~ log N / eta on almost every life; the MEAN over lives keeps that only for eta < 2 gap, beyond it grows about as N^(1-2 gap/eta). A step fading with age loses the log rate on every life.
# Loss = gap x turns on the worse act (expected chance summed). 20,000 lives. Power = local growth log2(loss(N)/loss(N/4))/2 from the last fourfold.
import sys,numpy as np
gap=float(sys.argv[1]);r=np.random.default_rng(int(10*gap));L,N=20000,65536
arms=[('constant %.2f = %.1f gap'%(k*gap,k),k*gap,0.) for k in(.5,1.,1.5,3.,6.)]+[('fading 2 gap t^-1/4',2*gap,.25)]
n=len(arms);E=np.array([a[1] for a in arms],'f4')[:,None];F=np.array([a[2] for a in arms],'f4')[:,None];l=np.zeros((n,L),'f4');R=np.zeros((n,L));out={}
for t in range(1,N+1):
    p=1/(1+np.exp(-l));R+=gap*(1-p);a=r.random(L,dtype='f4')<p;Y=r.standard_normal(L,dtype='f4')+gap*a;l+=E*(t**-F if t>1 else 1)*(a-p)*Y
    if t in(1024,4096,16384,65536):out[t]=(R.mean(1),R.std(1)/L**.5,np.median(R,1),(p<.5).mean(1))
print('gap %.2f | mean loss at 1,024 / 4,096 / 16,384 / 65,536 turns'%gap)
for i,(nm,e,f) in enumerate(arms):
    m=[out[t][0][i] for t in(1024,4096,16384,65536)];fo='' if f or e<2*gap else ' (foretold %.2f)'%(1-2*gap/e)
    print('   %-24s %s +- %.1f | median %.1f -> %.1f | power %.2f%s | still on the worse act %.3f'%(nm,' '.join('%.1f'%v for v in m),out[N][1][i],out[1024][2][i],out[N][2][i],np.log2(m[-1]/m[-2])/2,fo,out[N][3][i]))
