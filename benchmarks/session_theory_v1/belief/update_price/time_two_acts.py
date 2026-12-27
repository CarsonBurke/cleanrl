# Seconds of an uncertainty refresh and of 1,000 captured updates of td7_two_acts, and which kernels they go to.
import time, torch, numpy as np
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_two_acts import *
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks
configure_runtime()
L=TwoActs([TwoActsArm(seed=501+i%3,tell=i>2) for i in range(6)],[initial_networks(1,17,6,18)]*6,17,6,18,capacity=400000,max_episode_steps=1000,life=400000)
kept=torch.load("/var/tmp/oab/leak/kept_30000.pt",weights_only=False)["rows"]
for e in range(30):
    for k in range(6): L.staging[k].copy_(kept[k%2][e*1000:e*1000+1000])
    L.append([1000]*6)
def tic(): torch.cuda.synchronize(); return time.time()
L.refresh_doubt(); L.known=True; t=tic(); L.refresh_doubt(); print("refresh",tic()-t)
L._has_turn=lambda k,t: False
L.train([200]*6); t=tic(); L.train([1000]*6); print("1000 updates",tic()-t)
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p: L.refresh_doubt(); torch.cuda.synchronize()
print(p.key_averages().table(sort_by="cuda_time_total",row_limit=14,max_name_column_width=45)[:4200])
L.S["slot"].zero_()
with profile(activities=[ProfilerActivity.CUDA,ProfilerActivity.CPU]) as p: L._pair(); torch.cuda.synchronize()
ev={}
for e in p.events():
    if e.device_type==torch.autograd.DeviceType.CUDA: a=ev.setdefault(e.name[:70],[0,0]); a[0]+=1; a[1]+=e.device_time
for k,v in sorted(ev.items(),key=lambda x:-x[1][1])[:28]: print(f"{v[1]:8.0f}us {v[0]:4d} {k}")
