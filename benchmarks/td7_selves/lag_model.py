"""When does the paid critic come to prefer a skill whose pay is rising? The target networks are copied every P updates, so the critic's
view of the skill's lasting gain moves by one Bellman backup per copy: D <- g(n) + gamma * D, a time constant of P / (1 - gamma) updates.
Input, all measured on saved lives (horizon_need.py, growth.py): the skill's steady gain over the pay self rises 1.1/step per 10k steps, from
-12 where practice starts to sustain it; the spin-up from rest costs C = 1510 at g = -9.3 and 330 at g = +5.2. Exact fit is assumed."""
import numpy as np
C=lambda g:np.maximum(np.interp(g,[-9.3,5.2,10],[1510,330,40]),0); s=1.1e-4
def run(gam,P,g0=-12.,top=6.,pre=100e3,equal=1000):
    n=np.arange(0,900e3,P); g=np.minimum(g0+s*n,top); D=g0*(1-gam**(pre/P))/(1-gam); out=[]
    for x in g: D=x+gam*D; out.append((D,-C(x)+gam**100*D))
    D=np.array(out); z=-g0/s; first=lambda v:(n[np.argmax(v>0)]-z)/1e3 if (v>0).any() else np.nan
    return first(D[:,0]),first(D[:,1])
g=np.linspace(-12,6,20000); ideal=(g[np.argmax(g*900>C(g))]+12)/s/1e3-12/s/1e3
print(f"thousands of steps after the skill's steady pay passes the pay self's (the benchmark's own sum prefers it from rest after {ideal:.0f}k)")
print("gamma   "+"".join(f"  P={P:<4d} running / rest " for P in (250,100,50,25)))
for gam in (.99,.993,.995,.997,.998,.999): print(f"{gam:<7}"+"".join("  %9.0fk /%6.0fk    "%run(gam,P) for P in (250,100,50,25)))
print("fit error the lag predicts at gamma .99, P 250, in a steady ramp: -(gain per step^2)*H*tau =",round(-s*100*25000))
print("\ncopies sped up so that the lag P/(1-gamma) stays at v5's 25k updates")
for gam,P in ((.99,250),(.995,125),(.998,50),(.999,25)): print(gam,P,"running %.0fk rest %.0fk"%run(gam,P),"| pay-self target scale at 15/step",round(15/(1-gam)))
print("steady gain capped at +2, +6, +12 per step (how far rolling ends up ahead):")
for top in (2,6,12): print(top,[(gam,P,"running %.0fk rest %.0fk"%run(gam,P,top=top)) for gam,P in ((.99,250),(.995,250),(.995,125),(.998,50))])
