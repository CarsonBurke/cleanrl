# Astra's long-life example: chain of m steps, A,C pay 0 and end, B pays -delta and goes on, delta=m*eps/8. Scores A=0, C=-eps(1-w), B=-delta+2*delta*w.
# J = mean Q + mean h * max excess, rows weighted evenly. Prints argmin over w and the greedy loss there.
import numpy as np
w=np.linspace(-1,3,40001); eps=.001
for m in(4,16,64,250,1000):
    dl=m*eps/8; A=0*w; C=-eps*(1-w); B=-dl+2*dl*w; top=np.maximum(np.maximum(A,B),C); H=(m+1)/2
    b=np.maximum(np.maximum(-A,-C),np.maximum(-dl+top-B if m>1 else -9*np.ones_like(w),-dl-B)); J=(A+B+C)/3+H*b; i=J.argmin()
    print('steps',m,'w at the bottom %.3f'%w[i],'greedy takes B:',bool(B[i]>max(A[i],C[i])),'loss %.4f'%(m*dl if B[i]>max(A[i],C[i]) else 0),'= %.3f * m^2 eps; at w=0 the scores are within eps of the truth and lose 0'%(dl*m/(m*m*eps)))
