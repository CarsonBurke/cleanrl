"""Check of 361's pay loop: place 0 has acts A (p=1/4), B (p=3/4); to place 1 w.p. p, place 2 w.p. 1/4, else stay; pay at 0 is -s p, at 1 2s, at 2 0; s=-1.  Critic: one number for places 1 or 2, free rate, fitted to all rows so far; act greedy with counted landing shares told as in the note.  Best -1/6; claim: B share 1/3, loss T/12."""
import numpy as np
n,K=2000,100000; g=np.random.default_rng(1); s=-1.; P=np.zeros(n); R=np.zeros(n); D=np.zeros(n); B=np.zeros(n)
for k in range(1,K+1):
    if k<3: b=g.random(n)<.5
    else:
        d=np.maximum(D/(k-1),1e-9); rho_h=2*s*(R/(k-1))/d; h=(rho_h+s*P/(k-1))/(1+d)      # two moment equations
        b=(-s*.75+(.75+.25)*h)>(-s*.25+(.25+.25)*h)
    p=np.where(b,.75,.25); u=g.random(n); P+=p; R+=u<p; D+=u<p+.25; B+=b
T=K+D; pay=(-s*P+2*s*R)/T
print(f"B share {(B/K).mean():.4f} (claim .3333)  pay {pay.mean():.5f} (claim -.25)  loss per turn {(-1/6-pay).mean():.5f} (claim {1/12:.5f})",flush=True)
