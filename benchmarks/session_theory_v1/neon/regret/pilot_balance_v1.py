"""349: Astra's fixed-size pass that looks for change at the reader's own time scale (NOTES_RULE.md end, PilotBalance.lean), against 347's long balance.
One number, x=1, luck 1, change d a row; excess squared error over a reader told both, summed over a life.  pooled m: S,J,B,N,C0 are averaged over m answers followed at once (each keeps its own mean and traces; one of them sets the pilot).
Guess before running: excess like log T at every d (under 40 at 30000 for m=1), so far under 347's 339 and 1029; pooling 18 answers divides it by about 5.
Usage: pilot_balance_v1.py d"""
import sys, numpy as np
d=float(sys.argv[1]); T,n0,m=30000,2160,18; g=np.random.default_rng(1); n=n0; res=[]
def pool(a,on): return np.repeat(a.reshape(-1,m).mean(1),m) if on else a
def pick(a,on): return np.repeat(a.reshape(-1,m)[:,0],m) if on else a
th=g.normal(size=n); mt=np.zeros(n); pt=1.; Rt=np.zeros(n); st={}
for on in (0,1): st[on]={k:np.zeros(n) for k in ("mean","p","L","z","u","S","J","B","C0","N","av","Q","X","sQ","sA","sh","od","R")}
old=np.zeros(n)
with np.errstate(divide="ignore",invalid="ignore"):
  for i in range(1,T+1):
    y=th+g.normal(size=n); K=pt/(pt+1); mt+=K*(y-mt); Rt+=(mt-th)**2; pt=pt/(pt+1)+d; o2=(i-1)*i*(2*i-1)/6; ch=y-old if i>1 else y*0
    for on in (0,1):
        s=st[on]
        if i==1: s["mean"]=y.copy(); s["p"]=np.ones(n)
        else:
            L=s["L"]; p=np.where(np.isinf(L),1.,(s["p"]+L)/(1+s["p"]+L)); s["p"]=p; s["mean"]=s["mean"]+p*(y-s["mean"])
            lam=s["sh"]+1/(i*(i-1)); k=2*lam/(np.sqrt(lam*lam+4*lam)+lam); q=1-k
        a=(y-s["av"])/i; s["Q"]=s["Q"]-2*a*s["X"]+a*a*o2; s["X"]=s["X"]-a*o2; s["av"]=s["av"]+a
        if i>1:
            Ss=pool(s["S"],on)/(i-1) if i>2 else np.zeros(n); Dp=pick(s["sQprev"]/s["sA"],on) if i>2 else np.zeros(n); s["sh"]=np.where(Dp+Ss>0,Dp/(Dp+Ss),0.)
            if i>=3: s["N"]=s["N"]+1/k**3; s["B"]=s["B"]+(1+q)**2/(q*k)*s["z"]*s["u"]; s["C0"]=s["C0"]+1/(q*k)
            s["z"],s["u"]=q*s["z"]+ch,q*s["u"]+s["z"]; s["S"]=s["S"]+ch**2; s["J"]=s["J"]+ch*s["od"]; s["od"]=ch
            noise=np.maximum(0,-pool(s["J"],on)/i); drift=np.where(s["N"]>0,np.maximum(0,(pool(s["B"],on)+s["C0"]*noise)/s["N"]),0.); s["L"]=np.where(drift>0,drift/noise,0.)
            s["sQ"]=s["sQ"]+s["Q"]; s["sA"]=s["sA"]+(i*i-1)*(2*i*i+7)/180
        s["sQprev"]=s["sQ"]; s["R"]+=(s["mean"]-th)**2
    old=y
    if i in (300,3000,30000): res.append(" ".join(f"{'pooled18' if on else 'alone'} {(st[on]['R']-Rt).mean():.2f}±{(st[on]['R']-Rt).std()/n**.5:.2f}" for on in (0,1)))
    th=th+d**.5*g.normal(size=n)
print(f"d {d}: told {Rt.mean():.0f} | "+" | ".join(res),flush=True)
