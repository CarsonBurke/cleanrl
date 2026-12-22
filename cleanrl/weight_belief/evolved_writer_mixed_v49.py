"""V45 birth rule on random bodies, held fixed for all five episodes.

One body per generation shared across paired candidates. Pad Hopper with
zeros, keep native termination and discard simulator work after a fall.
Only episode five affects ES. No explicit task identity or countdown.
"""
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from functools import partial
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_metrics import gains
from cleanrl.weight_belief.evolved_writer_hc_v1 import estimate
from cleanrl.weight_belief.evolved_writer_hc_v20 import CANDIDATES, MONITORS, PAIRS
from cleanrl.weight_belief.evolved_writer_hc_v31 import mirrored, trial_fitness
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation

TASKS = ("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4")


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    seed: int = 1
    generations: int = 402
    sigma: float = .06
    lr: float = .035
    env_threads: int = 12
    eval_every: int = 100


class Lifetimes:
    def __init__(self, n, seed, native=False, *, population=partial(SelfPopulation, birth_rule=True)):
        self.pop = population(n, seed=seed, native=native)
        self.inputs = np.zeros((n,19),np.float32)
        self.graph = RolloutStepGraph(self.policy,1,n,(19,),"cuda")

    def policy(self, x):
        p = self.pop
        # The final column masks padding only. It is never visible to the policy.
        p.enabled.flatten().copy_(x[:,18])
        old = p.counter.clone()
        out = p.step(x[:,:18].contiguous())
        p.counter.copy_(torch.where(x[:,18].bool(),p.counter,old))
        return out

    def run(self, env, bank, seeds, lengths, *, erase=False):
        p = self.pop
        p.reset(bank)
        obs_dim = env.single_observation_space.shape[0]
        act_dim = env.single_action_space.shape[0]
        scores = np.zeros_like(seeds,dtype=np.float64)
        ages = np.zeros_like(seeds)
        x = self.inputs
        for e, limit in enumerate(lengths):
            obs,_ = env.reset(seed=seeds[e].tolist())
            p.boundary()
            if erase and hasattr(p, "erase"):
                p.erase()
            elif erase:
                p.w.copy_(p.initial)
                if hasattr(p, "incoming"):
                    p.incoming.zero_()
            x.fill(0)
            x[:,:obs_dim] = obs
            x[:,18] = 1
            alive = np.ones(len(bank),bool)
            for _ in range(int(limit)):
                cmd = self.graph.step(x)
                # Unused Hopper motor outputs do not feed back as phantom commands.
                if act_dim<6:
                    p.previous[:,act_dim:].zero_()
                obs,r,term,trunc,info = env.step(np.ascontiguousarray(cmd[:,:act_dim]))
                scores[e] += np.where(alive,r,0)
                ages[e] += alive
                done = (term|trunc)&alive
                x[:,:obs_dim] = obs
                x[:,17] = r
                x[:,18] = alive
                for j in np.flatnonzero(done):
                    x[j,:obs_dim] = info["final_observation"][j]
                alive &= ~done
                if not alive.any():
                    break
            # Exactly one terminal feedback write, including on the last live lane.
            self.graph.step(x)
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite return")
        return scores,ages


def _restore(source, args, version, params, opt, rng, schedule, pop):
    """Resume post-update state or recover the legacy task schedule for checked replay."""
    if source is None:
        return 0, 0, 0, []
    state_path = source/"state.pt"
    if state_path.exists():
        saved = torch.load(state_path, weights_only=True)
    else:
        latest = max(source.glob("center_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        saved = torch.load(latest, weights_only=True)
    if saved["version"] != version or any(saved["args"][key] != getattr(args,key)
                                          for key in ("seed","sigma","lr")):
        raise ValueError("Continuation requires the original model, seed, sigma and learning rate")
    last = saved["generation"]
    if last >= args.generations:
        raise ValueError("Set generations above the source generation")
    if not state_path.exists():
        if last != saved["args"]["generations"]:
            raise ValueError("Incomplete legacy run")
        # The original task permutation and physics seeds use the same RNG.
        # Generating a longer permutation up front would change every reset.
        return 0, 0, last, []
    params.copy_(saved["params"])
    opt.load_state_dict(saved["optimizer"])
    rng.bit_generator.state = saved["reset_rng"]
    schedule.bit_generator.state = saved["length_rng"]
    pop.rng.bit_generator.state = saved["policy_rng"]
    torch.cuda.set_rng_state(saved["mutation_rng"].cpu())
    return last, saved["steps"], 0, saved["remaining_tasks"]


def _save_state(folder, args, version, gen, steps, params, opt, rng, schedule, pop, remaining):
    tmp = folder/"state.tmp"
    torch.save(dict(version=version, args=vars(args), generation=gen, steps=steps,
                    params=params, optimizer=opt.state_dict(), remaining_tasks=remaining.tolist(),
                    reset_rng=rng.bit_generator.state, length_rng=schedule.bit_generator.state,
                    policy_rng=pop.rng.bit_generator.state, mutation_rng=torch.cuda.get_rng_state()),tmp)
    tmp.replace(folder/"state.pt")


@torch.no_grad()
def main(args, *, population=partial(SelfPopulation, birth_rule=True), version=49, hc_only=False):
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng([args.seed,49])
    schedule = np.random.default_rng([args.seed,34])
    parent = getattr(args,"continue_from","")
    source = Path(parent) if parent else None
    n = 2*CANDIDATES+MONITORS+2
    train = Lifetimes(n,args.seed,population=population)
    test = Lifetimes(16,args.seed,native=True,population=population)
    params = .15*torch.randn(train.pop.genes,device="cuda")
    opt = torch.optim.Adam([params],lr=args.lr,maximize=True,fused=True)
    bodies = TASKS[:1] if hc_only else TASKS
    suite = bodies[0] if hc_only else "MixedMuJoCo-v4"
    folder = Path("runs")/f"{suite}__{args.exp_name}__{args.seed}__{int(time.time())}"
    with ExitStack() as stack:
        log = stack.enter_context(SummaryWriter(str(folder)))
        def make(task,size):
            return stack.enter_context(closing(make_mujoco_vector_env(
                task,size,num_threads=args.env_threads,max_episode_steps=1001,copy=False)))
        envs = [make(task,n) for task in bodies]
        checks = [make(task,16) for task in bodies]
        held = np.random.default_rng(args.seed).integers(2_000_000_000,2_140_000_000,(5,64))[:,:16]
        offset, steps, replay, pending = _restore(source,args,version,params,opt,rng,schedule,train.pop)
        base_steps = steps
        tasks = np.asarray(pending,dtype=np.int64)
        start = time.perf_counter()
        for gen in range(offset+1,args.generations+1):
            if not len(tasks):
                end = replay if gen<=replay else args.generations
                tasks = np.concatenate([rng.permutation(3) for _ in range((end-gen+3)//3)])
                # Preserve the mixed run’s reset RNG stream for matched comparisons.
                if hc_only:
                    tasks.fill(0)
            task, tasks = tasks[0], tasks[1:]
            name = TASKS[task]
            center = params.clone()
            if gen<=replay and (gen%5==0 or gen==replay):
                expected = torch.load(source/f"center_{gen}.pt",weights_only=True)
                torch.testing.assert_close(center,expected["center"],rtol=0,atol=0,
                                           msg=f"Replay diverged at generation {gen}")
            noise = torch.randn(PAIRS,train.pop.genes,device="cuda")
            candidates = mirrored(center,noise,args.sigma)
            bank = torch.cat((candidates,candidates,center.expand(n-2*CANDIDATES,-1)))
            seeds = rng.integers(1_000_000_000,size=(5,MONITORS+4))
            seeds = np.concatenate((seeds[:,:2].repeat(CANDIDATES,axis=1),seeds[:,2:]),axis=1)
            lengths = schedule.integers(40,257,size=5)
            scores,ages = train.run(envs[task],bank,seeds,lengths)
            steps += int(ages.sum())
            fitness = trial_fitness(scores).mean(0)
            plus,minus = torch.as_tensor(fitness,device="cuda",dtype=params.dtype).chunk(2)
            params.grad = estimate(noise,plus,minus)
            opt.step()
            if gen<=replay:
                if gen%100==0 or gen==replay:
                    print(f"Verified replay through generation {gen}/{replay}",flush=True)
                    log.add_scalar("resume/verified_generation",gen,steps)
                    log.flush()
                if gen==replay:
                    _save_state(folder,args,version,gen,steps,params,opt,rng,schedule,train.pop,tasks)
                continue
            monitors = scores[:,2*CANDIDATES:-2]
            for i,value in enumerate(monitors.mean(1),1):
                log.add_scalar(f"{name}/episode_{i}",value,steps)
            for key,value in gains(monitors).items():
                log.add_scalar(f"{name}/{key}",value,steps)
            if hasattr(train.pop, "stats"):
                calls = int(ages[:,2*CANDIDATES:-2].sum())+5*MONITORS
                alpha = train.pop.stats[2*CANDIDATES:-2,1].sum().item()/calls
                log.add_scalar(f"{name}/alpha_mean",alpha,steps)
            if hasattr(train.pop, "lifetime_metrics"):
                for key,value in train.pop.lifetime_metrics(slice(2*CANDIDATES,-2),calls).items():
                    log.add_scalar(f"{name}/{key}",value,steps)
            log.add_scalar("charts/SPS",(steps-base_steps)/(time.perf_counter()-start),steps)
            log.add_scalar("evolution/generation",gen,steps)
            if gen%5==0 or gen==args.generations:
                torch.save(dict(center=center,generation=gen,args=vars(args),version=version),folder/f"center_{gen}.pt")
                if version >= 53:
                    _save_state(folder,args,version,gen,steps,params,opt,rng,schedule,train.pop,tasks)
                print(gen,name,steps,monitors.mean(1).round(1),flush=True)
                log.flush()
            if gen%args.eval_every==0 or gen==args.generations:
                for label,env in zip(bodies,checks):
                    for erase in (False,True):
                        values,eval_ages = test.run(env,center.expand(16,-1),held,[1000]*5,erase=erase)
                        key = "erase" if erase else "live"
                        log.add_scalar(f"eval/{label}/{key}_final",values[-1].mean(),steps)
                        for i, value in enumerate(values.mean(1),1):
                            log.add_scalar(f"eval/{label}/{key}_episode_{i}",value,steps)
                        np.save(folder/f"{label}_{key}_{gen}.npy",values)
                        if not erase and hasattr(test.pop, "lifetime_metrics"):
                            calls = int(eval_ages.sum())+5*16
                            for tag,value in test.pop.lifetime_metrics(slice(None),calls).items():
                                log.add_scalar(f"eval/{label}/{tag}",value,steps)
                        print("eval",gen,label,key,values.mean(1).round(1),flush=True)
                        if version >= 54:
                            short, _ = test.run(env,center.expand(16,-1),held,[148]*5,erase=erase)
                            log.add_scalar(f"eval148/{label}/{key}_final",short[-1].mean(),steps)
                            np.save(folder/f"{label}_{key}_148_{gen}.npy",short)
                            print("eval148",gen,label,key,short.mean(1).round(1),flush=True)
                log.flush()


if __name__=="__main__":
    main(tyro.cli(Args))
