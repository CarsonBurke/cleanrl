# reads persist_AT_0.npy. The runs saved promises with a wrong extra factor .01 (settled pay gained is E over the new weights' places of Q(new act)-Q(old act), no such factor); undone here.
import numpy as np
rng=np.random.default_rng(0)
for at in(100,300,700):
    o=np.load('/var/tmp/oab/leak/persist_%d_0.npy'%at);G=o[:,4];se=o[:,5]
    print('%d,000: pay %.2f -> %.2f | gain a move: mean %+.4f, spread %.3f, of which measuring %.3f | cos of neighbouring moves %.2f'%(at,o[0,6],o[-1,6]+G[-1],G.mean(),G.std(),(se**2).mean()**.5,o[1:,8].mean()))
    d=o[1:,6]-(o[:-1,6]+G[:-1]);print('   same weights measured twice on different luck and starts: differ by %.3f rms (their own bars say %.3f)'%((d**2).mean()**.5,(se**2).mean()**.5))
    for nm,c in(('kept',1),('lived',2),('own',3)):
        C=100*o[:,c]
        for lab,k in(('all',0),('after the first 5',5)):
            c_,g=C[k:],G[k:];b=c_@g/(c_@c_);e=g-b*c_;n=len(e);v=(e*e).mean();r=[(e[j:]*e[:-j]).mean()/v for j in(1,2,3)]
            bl=[]
            for m in(4,):
                f=n//m*m;E_=e[:f].reshape(-1,m).sum(1);bl.append(E_.var()/(m*e[:f].var()))
            print('   %-5s %-17s promised in all %.2f gained %.2f | per unit promised %.2f (+-%.2f) | corr %+.2f | what is left: neighbours %+.2f, two %+.2f, three apart %+.2f (chance +-%.2f), variance of sums of 4 over 4 x one %.2f'%(nm,lab,c_.sum(),g.sum(),b,(v/(c_@c_))**.5,np.corrcoef(c_,g)[0,1],*r,n**-.5,bl[0]))
