"""Item 207 on Astra's three turns: fair sign z is written to memory b = z; an idle turn; then a = b earns (1+a)/2.
Heads: F1+(z), F2(W), F3(b). W = tanh(w*b) is the idle turn's summary. One-turn lessons only, on the next forecast
taken as given (half squared error, plain gradient steps, exact means over z). fixed: w = 0 for good. trained: w moves too."""
import math
Z=(1,-1)
for name,w0,lr_w in (('fixed, merged',0.,0.),('trained from exactly merged',0.,.1),('trained from w = .01',.01,.1),('trained from w = -.01',-.01,.1)):
    w=w0; a1=b1=0.; a2=0.; b2=0.01; a3=b3=0.
    for k in range(6000):
        g=dict.fromkeys('a1 b1 a2 b2 w a3 b3'.split(),0.)
        for z in Z:
            W=math.tanh(w*z); F1=a1+b1*z; F2=a2+b2*W; F3=a3+b3*z; e1,e2,e3=F1-F2,F2-F3,F3-(1+z)/2
            g['a1']+=e1/2; g['b1']+=e1*z/2; g['a2']+=e2/2; g['b2']+=e2*W/2; g['w']+=e2*b2*(1-W*W)*z/2; g['a3']+=e3/2; g['b3']+=e3*z/2
        a1-=.1*g['a1'];b1-=.1*g['b1'];a2-=.1*g['a2'];b2-=.1*g['b2'];w-=lr_w*g['w'];a3-=.1*g['a3'];b3-=.1*g['b3']
    c=[a1+b1*z-(a1) for z in Z]; r=[(a3+b3*z)-(a2+b2*math.tanh(w*z)) for z in Z]
    print(f"{name:29s} credit of the first act {c[0]:+.3f} (true +.500) | idle turn's revision for z=+1: {r[0]:+.3f}, its mean over z: {sum(r)/2:+.4f}")
