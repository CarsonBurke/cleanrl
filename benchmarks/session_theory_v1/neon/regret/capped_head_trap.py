"""Item 217. Astra's trap: z = a(th) s, head w, Y=(1+s)/2, forecast (1+wz)/2, exact head from all marks each time
(ridge 1), th by its own square lesson. Head capped to [0,1] as in the example, or free."""
import numpy as np
rng=np.random.default_rng(1); a=lambda t:.5-t*t+1.5*t**4
for cap in (1,0):
    for th0 in (.05,.3,.45,.9):
        th=th0; s=rng.choice([-1,1],3000); tr=rng.random(3000)<.5; n=0; c=[]
        for i in range(3000):
            z=a(th); w=z*n/(z*z*n+1);  w=min(max(w,0),1) if cap else w      # marks re-read under today's encoder
            e=1-w*z; c.append(e*e/4)
            if tr[i]: n+=1; th=float(np.clip(th-.1*w*e*th*(1-3*th*th),-1,1))
        print(f"{'capped' if cap else 'free  '} head, start {th0}: end {th:+.3f} a={a(th):.3f} | error a question, last 1000: {np.mean(c[-1000:]):.5f} | summed {sum(c):.2f}")
