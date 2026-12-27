# A write can be truly useful every time and add up to nothing. th ~ N(0,1), each turn a free reading th + noise 1. One memory keeps all, one only the latest reading. Promised gain of the next write (true each time), gain net of what is dropped, and twice the loss.
import numpy as np
g=np.random.default_rng(0);B=20000;N=1000;th=g.normal(size=B);a=np.zeros(B);n=0;La=Lb=pr=net=0.;b=np.zeros(B);pb=1.
for t in range(N):
    La+=((a-th)**2).mean();Lb+=((b-th)**2).mean();y=th+g.normal(size=B);a=(a*(n+1)+y)/(n+2);n+=1;pr+=pb-1/(1/pb+1);net+=pb-.5;b=y/2;pb=.5
print('N %d | keeps all: twice loss %.1f | keeps the latest: twice loss %.1f, promised gains add to %.1f, net of what is dropped %.2f, true fall in doubt %.2f'%(N,La,Lb,pr,net,1-((b-th)**2).mean()))
