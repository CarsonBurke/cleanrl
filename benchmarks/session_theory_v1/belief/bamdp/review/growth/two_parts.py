# exact values of `tries` by number of tries, and of trying one by one (usage: two_parts.py x)
import sys; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from small import *
for taus in ((8,),(4,6,8)):
    W=world(.03,'step',taus,(0.,)); print('tries N=100 n=9 tau',taus,[(m,round(m*9/100,2),round(tries(W,100,m,9,.05),4)) for m in range(3,9)])
W=world(.03,'step',(50,),(0.,)); print('N=1000 n=51', [(m,round(m*51/1000,2),round(tries(W,1000,m,51,.05),4)) for m in range(6,13)])
import numpy as np
# what a plan that sees a find at once gets, tries n long, nothing else pays: share, breadth in the mean
for n in (10,20,30,50):
    p=.03; m=N=1000//n; v=sum(p*(1-p)**(i-1)*(1000-i*n) for i in range(1,m+1))/1000; b=sum(p*(1-p)**(i-1)*i*n for i in range(1,m+1))/1000+(1-p)**m*(m*n/1000)
    t=max((1-k*n/1000)*(1-(1-p)**k) for k in range(1,m+1)); print(n,'one by one %.2f, share in breadth %.2f, best two parts %.2f'%(v,b,t))
W=world(.03,'step',(4,6,8),(0.,)); print('digits', tries(W,100,5,9,.05), tries(W,100,6,9,.05))
