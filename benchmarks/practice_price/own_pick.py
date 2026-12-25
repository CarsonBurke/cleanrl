import numpy as np, json; O="/var/tmp/infogain/own/"; C=17; name=lambda k:("+" if k<C else "-")+str(k%C)
z={n:np.load(O+n+".npz") for n in ("past_50","past_75","past_100","v8_100","v11_100")}
for q in ("net","aim"):
    for n,v in z.items(): print(q,n,np.round(v[q].mean(1),2 if q=="aim" else 1).tolist())
print("pay self",{n:v["pay"][0].mean().round() for n,v in z.items()}, "corr aim past vs v8",np.corrcoef(z["past_100"]["aim"].mean(1),z["v8_100"]["aim"].mean(1))[0,1].round(2))
for n in ("past_100","v8_100"):
    v=z[n]; r=[]
    for q,al in (("net","all"),("aim","all_aim")):
        a=v[al].mean(1); own=v[q].mean(1); best=np.array([max((1 if k<C else -1)*a[j,k%C] for j in range(35) if j!=1+k) for k in range(34)]); gap=best-own; gap[[1,18]]=-9; o=np.argsort(-gap)[:5]; r.append((q,[(name(k),round(own[k],2),round(best[k],2)) for k in o]))
    print(n,r)
    if n=="past_100": gn=v["net"]; 
print("sd over episodes of net", np.round(z["past_100"]["net"].std(1)[[1,18]],2), "seconds of life at steps", z["past_100"]["speed"].max().round())
