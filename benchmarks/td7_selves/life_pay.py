import sys; sys.path.insert(0,"scripts")
import glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E
runs=["td7_selves_v1_control","td7_infogain_v1_control","td7_infogain_v4_control","td7_practice_control_v1","td7_practice_control_v1_fixedshare","td7_practice_value_v5","td7_practice_value_v7","td7_practice_value_v8"]
marks=[100,200,300,400,500,700,1000]
for r in runs:
    d=glob.glob(f"runs/HalfCheetah-v4__{r}__1__*")[0]; e=E(d,size_guidance={"scalars":0}); e.Reload(); tags=e.Tags()["scalars"]
    t=next((x for x in ("life/mixed_return","life/return","life/episode_return","charts/lived_return") if x in tags),None)
    if t is None: print(r,"no life tag",[x for x in tags if "life" in x or "return" in x or "reward" in x][:12]); continue
    s=e.Scalars(t); out=[]; bb=e.Scalars("breaks/lived_episodes") if "breaks/lived_episodes" in tags else []; bad=[]; p=0
    for x in bb:
        if x.value>p: bad.append(x.step)
        p=x.value
    for m in marks:
        v=[x.value for x in s if x.step<=m*1000 and not x.step in bad]; out.append(f"{sum(v)/1e6:7.2f}" if s[-1].step>=m*990 else "      -")
    b=e.Scalars("breaks/lived_episodes") if "breaks/lived_episodes" in tags else []
    f=next((x.step for x in b if x.value>0),None); print(f"{r:38s}",*out,"first break",f,t,len(s),"dropped",sum(x.step in bad for x in s))
