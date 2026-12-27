# What do updates cost apart from their promise? gain = K p - c s, s = mean squared move of the acts. Six chains of 12.
import numpy as np
D=[(a,b,np.load('/var/tmp/oab/leak/cost_%d_%s.npz'%(a,b))) for a in(300,700) for b in('price','double','small')]
def fit(X,y):
    b,*_=np.linalg.lstsq(X,y,rcond=None);r=y-X@b;S=np.linalg.inv(X.T@X)*(r@r)/max(len(y)-X.shape[1],1);return b,np.diag(S)**.5,(r@r/len(y))**.5
for a,b,d in D:
    p,s,f,o,t=(d[k] for k in('p','moved','first','own','true'))
    print(a,b,'rms move',np.sqrt(s).round(3),'\n   promise',p.round(2),'first order',f.round(2),'\n   own    ',o.round(2),'\n   true   ',t.round(2))
for name,sel in(('all',D),('300k',D[:3]),('700k',D[3:])):
    p,s,f,o,t=(np.concatenate([d[k] for *_,d in sel]) for k in('p','moved','first','own','true'))
    for y,yn in((t,'true'),(o,'own')):
        for X,xn in((p[:,None],'p'),(np.c_[p,-s],'p,s'),(np.c_[f,-s],'first,s'),(-s[:,None],'s')):
            c,e,r=fit(X,y);print('%s %-4s ~ %-8s'%(name,yn,xn),' '.join('%.2f+-%.2f'%z for z in zip(c,e)),'left %.3f of %.3f'%(r,(y@y/len(y))**.5))
# leave a chain out: fit on own pay of the others, judge on the truth of this one
for X_,n in((lambda d:d['p'][:,None],'p'),(lambda d:np.c_[d['p'],-d['moved']],'p,s'),(lambda d:np.c_[d['first'],-d['moved']],'first,s')):
    E=[];Z=[]
    for i,(a,b,d) in enumerate(D):
        O=[x[2] for j,x in enumerate(D) if j!=i];c,*_=fit(np.concatenate([X_(x) for x in O]),np.concatenate([x['own'] for x in O]));E.append(d['true']-X_(d)@c);Z.append(d['true'])
    print('chain left out, %-8s'%n,'left',[round(float((e@e/len(e))**.5),2) for e in E],'of',[round(float((z@z/len(z))**.5),2) for z in Z])
