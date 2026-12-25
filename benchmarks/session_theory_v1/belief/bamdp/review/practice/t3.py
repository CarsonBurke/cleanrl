"""Surprise family (loss of the last skill not foreseen), ALL campaigns; and the lagged rule on it"""
import sys
from solve import *
def surprise(J):
    many=[2**(J-1-k) if k<J else 1 for k in range(J+1)]; t=sum(many); w=[Fr(a,t) for a in many]
    y=[[[int(i==J or o==i) for o in range(J+1)]]+[[0]*(J+1)] for i in range(J+1)]  # one practice shows all
    f=[]
    for i in range(J+1):
        if i==J: f.append([[Fr(4*2**J if o==J else 0) for o in range(J+1)],[Fr(0)]*(J+1)])
        else: f.append([[Fr(2**i)]*(J+1),[Fr(0 if o==i else 2**i) for o in range(J+1)]])
    return w,y,f
if __name__=="__main__":
 for J in range(1,6):
  for N in ([2*J+20,16*2**J] if J<5 else [2*J+20,16*2**J]):
    s=tape(*surprise(J),1); b=s.bayes(s.start,N)
    print(J,N,'bayes',float(b),'price rule/bayes',[round(float(s.greedy(s.start,N,e)/b),4) for e in (True,False)],'1+J/4 =',1+J/4,flush=True)
