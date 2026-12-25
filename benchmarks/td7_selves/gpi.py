"""DIAGNOSTIC, not part of the method. Would the paid self have switched earlier had it acted as the best of its selves, by its own critic (min of two)? Saved v3 policies, CPU, measurement only."""
import sys,glob,numpy as np,torch,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(2)
s=importlib.util.spec_from_file_location("t","cleanrl/td7/selves/td7_practice_value_v4.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
D=glob.glob(f"runs/*{sys.argv[1]}__1__*")[0]; N=20; envs=[gym.make("HalfCheetah-v4") for _ in range(N)]; br=[T.Breaks(e) for e in envs]
W,names=T.named_wants(17)
for st in sys.argv[2].split(","):
    sv=torch.load(f"{D}/pay_{st}.cleanrl_model",map_location="cpu",weights_only=False); sense=T.make_sense(sv["positions"])
    E=T.Encoder(25,6);A=T.Actor(25,6,18,state_dependent=True);Q=T.TwinCritic(25,6,18); E.load_state_dict(sv["fixed_encoder"]);A.load_state_dict(sv["actor"]);Q.load_state_dict(sv["critic"])
    ray=lambda k,sg:np.stack([np.eye(18)[0]*np.cos(t)+np.eye(18)[1+k]*sg*np.sin(t) for t in np.radians([22.5,45,67.5,90])])
    sets={"pay self":W[:1],"pay|+1 bare":np.concatenate([W[:1],ray(1,1)[3:]]),"pay|+1 ray":np.concatenate([W[:1],ray(1,1)]),"pay|control -0 ray":np.concatenate([W[:1],ray(0,-1)]),"pay|all 68":W,"+1 at 22.5 only":ray(1,1)[:1],"+1 at 45 only":ray(1,1)[1:2],"+1 bare only":ray(1,1)[3:]}
    for nm,C in sets.items():
        C=torch.tensor(np.asarray(C)).float(); K=len(C); picks=np.zeros(K); lead=[]; first=[]
        [e.reset(seed=4000+i) for i,e in enumerate(envs)]; count=[0]; log=np.zeros((1000,N),int); margin=np.zeros((1000,N))
        def pol(o,_):
            with torch.no_grad():
                x=torch.tensor(sense(o)).float(); z=E.zs(x); X=x.repeat_interleave(K,0); Z=z.repeat_interleave(K,0); w=C.repeat(N,1); a,_s=A(X,Z,w)
                if K==1: return a.numpy(),None
                q=Q(X,a,E.zsa(Z,a),Z,w)[:,:,0].min(1)[0].view(N,K); j=q.argmax(1); log[count[0]]=j.numpy(); margin[count[0]]=(q.max(1)[0]-q[:,0]).numpy(); count[0]+=1
                return a.view(N,K,-1)[torch.arange(N),j].numpy(),None
        r,c,v,b=T.evaluate(pol,lambda o:o,envs,br,np.zeros((N,1)),1.0); tu=c[:,1]/6.283
        ex=""
        if K>1:
            sh=np.bincount(log.ravel(),minlength=K)/log.size; ex=f"acts as pay {sh[0]:.2f}, first 50 steps {np.mean(log[:50]==0):.2f}; mean margin {margin.mean():.1f} (first 50 {margin[:50].mean():.1f})"
            if K>10: ex+=" top "+", ".join(f"{names[i]} {sh[i]:.2f}" for i in np.argsort(-sh)[:4])
        print(f"{int(st)//1000}k {nm:20s} pay {r.mean():6.0f} ± {r.std(ddof=1)/N**.5:4.0f}  turns {tu.mean():6.1f}, rolling episodes {(tu>30).sum()}/{N}, broke {b.sum()} | {ex}",flush=True)
