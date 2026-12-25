"""Summary of fork.py from its queue logs (jobs 46529, 46530, 46554, 46555): each arm against base, and the noise between two forks. usage: python fork_summary.py"""
import subprocess,re,numpy as np
R={}
for j in "46529 46530 46554 46555".split():
    for l in subprocess.run(["mlq","logs",j],capture_output=True,text=True).stdout.splitlines():
        m=re.match(r"(\w+)\s+seed (\d) \+\s*(\d+)k",l)
        if m: v=re.findall(r"(\d+):\s+(-?\d+) \(\s*(-?\d+) turns(, broke)?",l); R.setdefault(m[1],{}).setdefault(int(m[3]),[]).append([[int(x[1]),int(x[2])] for x in v])
B=np.array(R["base"][60]).astype(float); sd=[]
for a in R:
    X=np.array(R[a][60]).astype(float); sd.append((X[0,1:4]-X[1,1:4]).mean(0)); m=X[:,1:4].mean((0,1))
    late=np.array([np.array(R[a][k])[:,1:4].mean((0,1)) for k in (40,50,60)]).mean(0); lb=np.array([np.array(R["base"][k])[:,1:4].mean((0,1)) for k in (40,50,60)]).mean(0)
    print(f"{a:8s} +60k mixtures (30-60 deg) pay {m[0]:6.0f} turns {m[1]:4.0f} | pay self {X[:,0,0].mean():6.0f} turns {X[:,0,1]} | mean of 40-60k minus base: pay {late[0]-lb[0]:+6.0f} turns {late[1]-lb[1]:+4.0f}")
sd=np.array(sd); s=(sd**2).mean(0)**.5/2**.5; print("sd of one fork: pay %.0f turns %.1f -> detectable with two seeds each: pay %.0f turns %.1f"%(s[0],s[1],2.8*s[0],2.8*s[1]))
