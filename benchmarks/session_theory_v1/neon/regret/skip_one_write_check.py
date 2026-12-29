"""Item 201: worth of one write, read from the course lived with it. Exact enumeration, hidden sign H.
Memory b is any deterministic code on the record; 'skip' starts it without the first write, then both
codes read the SAME later rows. E+[sum_j (1-W_j) r_j] must equal E+[sum r] - E-[sum r] after the row,
and E+(W_n-1)^2 = sum_j E+ W_{j-1}^2 (chi2_j). Random laws; body law depends on H and all past acts."""
import itertools, math, numpy as np
rng=np.random.default_rng(1); worst=[0,0,0]; bias_bad=0
for trial in range(60):
    n=5; pH=rng.random(); acts=(0,1)
    body=rng.normal(size=(2,2**n,2)); pay=rng.normal(size=(2,2,2)); th=rng.normal(size=4)*1.5; w=rng.normal(size=3)
    def pi(b): return 1/(1+math.exp(-b))
    base=rng.normal(size=(n,2**n))
    # memory: b' = tanh(w.(b, act, pay)) ; first write puts b0 = th[0], skipped leaves th[1]
    tot=dict(p=0,m=0,lab=0,chi=0,chiS=0,good=0,bad=0)
    for H in (0,1):
        pr=pH if H else 1-pH
        for tape in itertools.product((0,1),repeat=2*n):          # act, landing bit per turn
            bp,bm=th[0],th[1]; Pp=Pm=pr; W=1.; G=lab=good=bad=0.; hist=0; W2=[]
            for j in range(n):
                a,o=tape[2*j],tape[2*j+1]
                qp=pi(bp) if a else 1-pi(bp); qm=pi(bm) if a else 1-pi(bm)
                po=1/(1+math.exp(-body[H,hist,a])); po=po if o else 1-po
                chi=pi(bm)**2/pi(bp)+(1-pi(bm))**2/(1-pi(bp))-1; W2.append(W*W*chi)
                good+=W*(1-qm/qp)*base[j,hist]; 
                Pp*=qp*po; Pm*=qm*po; W*=qm/qp; bad+=(1-W)*base[j,hist]
                r=pay[H,a,o]; G+=r; lab+=(1-W)*r; hist=(2*hist+o)
                bp=2*math.tanh(w@np.array([bp,a,r])); bm=2*math.tanh(w@np.array([bm,a,r]))
            tot['p']+=Pp*G; tot['m']+=Pm*G; tot['lab']+=Pp*lab; tot['chi']+=Pp*(W-1)**2
            tot['chiS']+=Pp*sum(W2); tot['good']+=Pp*good; tot['bad']+=Pp*bad
    worst=[max(worst[0],abs(tot['lab']-(tot['p']-tot['m']))),max(worst[1],abs(tot['chi']/tot['chiS']-1)),max(worst[2],abs(tot['good']))]
    bias_bad=max(bias_bad,abs(tot['bad']))
print(f"worth identity, worst error {worst[0]:.1e} | variance identity, worst relative error {worst[1]:.1e}")
print(f"baselines that depend on history: (1-ratio)W b, worst mean {worst[2]:.1e} | wrong baseline (1-W_j)b_j, worst mean {bias_bad:.2f}")

# Turn-by-turn form: E+ - E- = sum_j E-[ sum_a (pi+_j - pi-_j)(a) Q+_j(record, a) ], Q+ = pay to the end if the
# written code acts from j on, both codes having read the same record. Known body (H seen), backward recursion.
def go(H,j,hist,bp,bm,P):
    """returns (V+ , V-, sum of priced act changes along the skipped course)"""
    if j==P['n']: return 0.,0.,0.
    vp=vm=s=0.; pi=lambda b:1/(1+math.exp(-b))
    for a in (0,1):
        qp=pi(bp) if a else 1-pi(bp); qm=pi(bm) if a else 1-pi(bm); Qp=Qm=S=0.
        for o in (0,1):
            po=1/(1+math.exp(-P['body'][H,hist,a])); po=po if o else 1-po; r=P['pay'][H,a,o]
            x,y,z=go(H,j+1,2*hist+o,2*math.tanh(P['w']@np.array([bp,a,r])),2*math.tanh(P['w']@np.array([bm,a,r])),P)
            Qp+=po*(r+x); Qm+=po*(r+y); S+=po*z
        vp+=qp*Qp; vm+=qm*Qm; s+=qm*S+(qp-qm)*Qp
    return vp,vm,s
e=0
for _ in range(60):
    P=dict(n=5,body=rng.normal(size=(2,32,2)),pay=rng.normal(size=(2,2,2)),w=rng.normal(size=3)); b=rng.normal(size=2)*1.5
    for H in (0,1):
        x,y,z=go(H,0,0,b[0],b[1],P); e=max(e,abs(x-y-z))
print(f"turn-by-turn form, worst error {e:.1e}")
