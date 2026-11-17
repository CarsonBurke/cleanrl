"""Fixed pre-touchdown material-velocity alignment circuit, compiled to C99.

The original centrifugal feedforward plus native viscous compensation is
unchanged. A geometry-feature readout forms a floating-base foot Jacobian and
an analytic2x2 task-inertia pseudoinverse, then brakes incoming material
velocity before contact. Alignment fades through the native contact width.
Runtime is NPZ constants, trig, matrix arithmetic, reciprocal and clamps only;
no physics query, optimization, future rollout or external clock is present.
This is one restored-state diagnostic, not an ordinary-reset performer.
"""
from __future__ import annotations
import time
_IMPORT_START=time.perf_counter()
import ctypes
import hashlib
from pathlib import Path
import numpy as np
_IMPORT_MS=(time.perf_counter()-_IMPORT_START)*1000

SHAPES=dict(incidence=(7,7),position_weights=(10,14),jacobian_weights=(70,14),point_origins=(5,2),
    foot_incidence=(2,7),radii=(2,),frequencies=(21,6),momentum_readout=(43,7),motor_A=(6,),motor_B=(6,),
    inverse_gear=(6,),damping_over_gear=(6,),inverse_reduced_mass=(6,6),activation_constants=(3,))


def load_weights(path):
    with np.load(path,allow_pickle=False) as saved:
        if str(saved['format'])!='programmed_touchdown_alignment_v1':raise ValueError('Wrong fixed alignment policy')
        weights={name:np.ascontiguousarray(saved[name],dtype=np.float32) for name in SHAPES}
    for name,shape in SHAPES.items():
        if weights[name].shape!=shape or not np.isfinite(weights[name]).all():raise ValueError('Malformed '+name)
    return weights


def weight_digest(weights):
    digest=hashlib.sha256()
    for name in SHAPES:digest.update(name.encode());digest.update(np.asarray(weights[name],dtype='<f4').tobytes())
    return digest.hexdigest()


class NumpyAlignmentPolicy:
    def __init__(self,path):
        self.weights=load_weights(path)
        for name,value in self.weights.items():value.setflags(write=False);setattr(self,name,value)
        self.diagnostics=np.empty(34,np.float32)

    def __call__(self,raw):
        raw=np.asarray(raw,np.float32)
        phase=self.incidence@raw[1:8]
        feature=np.r_[np.cos(phase),np.sin(phase)].astype(np.float32)
        points=(self.position_weights@feature).reshape(5,2)+self.point_origins;points[:,1]+=raw[0]
        jacobian=(self.jacobian_weights@feature).reshape(5,2,7)
        velocity=jacobian@raw[10:17]+raw[8:10]
        phases=self.frequencies@raw[2:8]
        hf=np.empty(43,np.float32);hf[0]=1;hf[1::2],hf[2::2]=np.cos(phases),np.sin(phases)
        connection=hf@self.momentum_readout
        momentum=connection@raw[10:17]
        select=[0 if points[0,1]<=points[1,1] else 1,2 if points[2,1]<=points[3,1] else 3]
        h,width,relative_rank=self.activation_constants
        torque=np.zeros(6,np.float32)
        for foot,index in enumerate(select):
            p=points[index].copy();p[1]-=self.radii[foot]
            j=jacobian[index].copy();j[0]-=self.radii[foot]*self.foot_incidence[foot]
            v=j@raw[10:17]+raw[8:10]
            r=p-points[4]
            jeff=j[:,1:]-jacobian[4,:,1:]-np.array([r[1],-r[0]],np.float32)[:,None]*(connection[1:]/connection[0])[None]
            task=jeff@self.inverse_reduced_mass@jeff.T
            a,d=task[0,0],task[1,1];b=np.float32(.5)*(task[0,1]+task[1,0])
            trace=a+d
            discriminant=np.sqrt(np.maximum(np.float32(0),(a-d)*(a-d)+np.float32(4)*b*b))
            maximum=np.float32(.5)*(trace+discriminant);minimum=np.float32(.5)*(trace-discriminant)
            if maximum<=0:
                inverse=np.zeros((2,2),np.float32);rank=0
            elif minimum>relative_rank*maximum:
                inverse=np.array([[d,-b],[-b,a]],np.float32)/(a*d-b*b);rank=2
            else:
                inverse=np.array([[a,b],[b,d]],np.float32)/(trace*trace);rank=1
            gap=p[1]
            beta=np.clip(np.float32(1)-np.maximum(gap,np.float32(0))/(self.radii[foot]+np.maximum(np.float32(0),-v[1])*h),0,1)
            loaded=np.clip(-gap/width,0,1)
            incoming=np.float32(v[1]<0)
            weight=beta*(np.float32(1)-loaded)*incoming
            error=np.array([v[0],np.minimum(v[1],np.float32(0))],np.float32)
            force=-(inverse@error)/h
            torque+=np.float32(weight)*(jeff.T@force)
            self.diagnostics[foot*10:foot*10+10]=[gap,v[0],v[1],beta,loaded,incoming,weight,rank,force[0],force[1]]
        base=self.motor_A*(raw[10]*raw[10])+self.motor_B+self.damping_over_gear*raw[11:17]
        baseclip=np.clip(base,-1,1)
        output=np.clip(base+torque*self.inverse_gear,-1,1).astype(np.float32)
        self.diagnostics[20:26]=[momentum,points[4,1],velocity[4,0],velocity[4,1],
            torque@raw[11:17],((output-baseclip)/self.inverse_gear)@raw[11:17]]
        self.diagnostics[26:32]=torque
        self.diagnostics[32:]=[connection[0],np.max(abs(torque))]
        return output


C_GRAPH=r'''
static float dot(const float *a,const float *b,int n){float x=0;for(int i=0;i<n;++i)x+=a[i]*b[i];return x;}
static float clip(float x,float l,float h){return fminf(fmaxf(x,l),h);}
void touchdown_action(const float *raw,float *output,float *diag){
 float feature[14],point[10],j[70],velocity[10];
 for(int k=0;k<7;++k){float p=dot(w_incidence+7*k,raw+1,7);feature[k]=cosf(p);feature[k+7]=sinf(p);}
 for(int r=0;r<10;++r){point[r]=dot(w_position_weights+14*r,feature,14)+w_point_origins[r];if(r%2)point[r]+=raw[0];}
 for(int r=0;r<70;++r)j[r]=dot(w_jacobian_weights+14*r,feature,14);
 for(int r=0;r<10;++r)velocity[r]=dot(j+7*r,raw+10,7)+raw[8+r%2];
 float hf[43],c[7];hf[0]=1;
 for(int k=0;k<21;++k){float p=dot(w_frequencies+6*k,raw+2,6);hf[2*k+1]=cosf(p);hf[2*k+2]=sinf(p);}
 for(int r=0;r<7;++r){c[r]=0;for(int k=0;k<43;++k)c[r]+=hf[k]*w_momentum_readout[7*k+r];}
 float momentum=dot(c,raw+10,7),h=w_activation_constants[0],width=w_activation_constants[1],tol=w_activation_constants[2];
 int select[2]={point[1]<=point[3]?0:1,point[5]<=point[7]?2:3};float torque[6]={0,0,0,0,0,0};
 for(int f=0;f<2;++f){
  int index=select[f];float gap=point[2*index+1]-w_radii[f],rx=point[2*index]-point[8],rz=gap-point[9];
  float material[14],v[2],jeff[12],jm[12];
  for(int a=0;a<2;++a){for(int k=0;k<7;++k){material[7*a+k]=j[(2*index+a)*7+k];if(a==0)material[7*a+k]-=w_radii[f]*w_foot_incidence[7*f+k];}
   v[a]=dot(material+7*a,raw+10,7)+raw[8+a];
   for(int k=0;k<6;++k)jeff[6*a+k]=material[7*a+k+1]-j[(8+a)*7+k+1]-(a==0?rz:-rx)*(c[k+1]/c[0]);
  }
  for(int a=0;a<2;++a)for(int k=0;k<6;++k){jm[6*a+k]=0;for(int z=0;z<6;++z)jm[6*a+k]+=jeff[6*a+z]*w_inverse_reduced_mass[6*z+k];}
  float a=dot(jm,jeff,6),d=dot(jm+6,jeff+6,6),b=.5f*(dot(jm,jeff+6,6)+dot(jm+6,jeff,6));
  float tr=a+d,disc=sqrtf(fmaxf(0,(a-d)*(a-d)+4*b*b)),maximum=.5f*(tr+disc),minimum=.5f*(tr-disc);
  float p00=0,p01=0,p11=0,rank=0;
  if(maximum>0){if(minimum>tol*maximum){float det=a*d-b*b;p00=d/det;p01=-b/det;p11=a/det;rank=2;}
   else{p00=a/(tr*tr);p01=b/(tr*tr);p11=d/(tr*tr);rank=1;}}
  float beta=clip(1-fmaxf(gap,0)/(w_radii[f]+fmaxf(0,-v[1])*h),0,1),loaded=clip(-gap/width,0,1),incoming=v[1]<0?1:0;
  float weight=beta*(1-loaded)*incoming,ez=fminf(v[1],0),fx=-(p00*v[0]+p01*ez)/h,fz=-(p01*v[0]+p11*ez)/h;
  for(int k=0;k<6;++k)torque[k]+=weight*(jeff[k]*fx+jeff[6+k]*fz);
  int o=10*f;diag[o]=gap;diag[o+1]=v[0];diag[o+2]=v[1];diag[o+3]=beta;diag[o+4]=loaded;diag[o+5]=incoming;diag[o+6]=weight;diag[o+7]=rank;diag[o+8]=fx;diag[o+9]=fz;
 }
 float requestedpower=dot(torque,raw+11,6),actualpower=0,maxabs=0;
 for(int k=0;k<6;++k){float base=w_motor_A[k]*(raw[10]*raw[10])+w_motor_B[k]+w_damping_over_gear[k]*raw[k+11];float old=clip(base,-1,1);
  output[k]=clip(base+torque[k]*w_inverse_gear[k],-1,1);actualpower+=(output[k]-old)/w_inverse_gear[k]*raw[k+11];diag[26+k]=torque[k];maxabs=fmaxf(maxabs,fabsf(torque[k]));}
 diag[20]=momentum;diag[21]=point[9];diag[22]=velocity[8];diag[23]=velocity[9];diag[24]=requestedpower;diag[25]=actualpower;diag[32]=c[0];diag[33]=maxabs;
}
'''


def emit_c(values):
    chunks=['/* Fixed touchdown alignment activation; no fast math. */\n#include <math.h>\n']
    for name in SHAPES:
        x=values[name].ravel();lines=[', '.join(float(v).hex()+'f' for v in x[s:s+8]) for s in range(0,len(x),8)]
        chunks.append('static const float w_'+name+'['+str(len(x))+']={\n'+',\n'.join(lines)+'\n};\n')
    chunks.append('const char *touchdown_weights_sha256(void){return "'+weight_digest(values)+'";}\n');chunks.append(C_GRAPH)
    return ''.join(chunks)


def build_kernel(artifact):
    import subprocess
    start=time.perf_counter();values=load_weights(artifact);source=emit_c(values);code=Path(__file__).with_suffix('.c');code.write_text(source)
    compiler=subprocess.run(['cc','--version'],check=True,text=True,capture_output=True).stdout.splitlines()[0]
    flags=['-O3','-std=c99','-shared','-fPIC','-ffp-contract=off'];key=hashlib.sha256((source+compiler+repr(flags)).encode()).hexdigest()
    cache=Path('.cache/weight_programming_sol61/programmed_touchdown_alignment_v1')/key;cache.mkdir(parents=True,exist_ok=True);lib=cache/'kernel.so'
    cmd=['cc',*flags,str(code.resolve()),'-o',str(lib.resolve()),'-lm'];cached=lib.exists();t=time.perf_counter()
    if not cached:subprocess.run(cmd,check=True,capture_output=True,text=True)
    return lib,dict(compiler=compiler,command=cmd,cached=cached,cache_key=key,compile_ms=(time.perf_counter()-t)*1000,
        offline_tooling_ms=(time.perf_counter()-start)*1000,C_source_sha256=hashlib.sha256(source.encode()).hexdigest(),library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest())


class CompiledAlignmentPolicy:
    def __init__(self,path,library):
        self._library=ctypes.CDLL(str(Path(library).resolve()));identity=self._library.touchdown_weights_sha256;identity.argtypes=[];identity.restype=ctypes.c_char_p
        if identity().decode()!=weight_digest(load_weights(path)):raise ValueError('NPZ/C weights differ')
        pointer=ctypes.POINTER(ctypes.c_float);self._action=self._library.touchdown_action;self._action.argtypes=[pointer,pointer,pointer];self._action.restype=None
        self._input=np.empty(17,np.float32);self.output=np.empty(6,np.float32);self.diagnostics=np.empty(34,np.float32)
        self._pointers=[v.ctypes.data_as(pointer) for v in (self._input,self.output,self.diagnostics)]
    def __call__(self,raw):
        np.copyto(self._input,np.asarray(raw),casting='unsafe');self._action(*self._pointers);return self.output


def main():
    import io,json
    prep=time.perf_counter()
    paths={name:Path('benchmarks/weight_programming_sol61')/(name+'.npz') for name in ('programmed_rotary_stance_v2','native_spoke_replay_v2','programmed_spoke_feedback_v1')}
    contents={n:p.read_bytes() for n,p in paths.items()};saved={n:np.load(io.BytesIO(blob),allow_pickle=False) for n,blob in contents.items()}
    import_start=time.perf_counter()
    import gymnasium,mujoco
    from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry
    from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy
    physics_import_ms=(time.perf_counter()-import_start)*1000
    env_start=time.perf_counter();env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    source=saved['native_spoke_replay_v2'];feature=saved['programmed_rotary_stance_v2']
    shape=source['qshape'].copy();initial=source['initial_state'].copy()
    geometry=PlanarGeometry(model);mass=geometry.mass_matrix(np.r_[0.,0.,0.,shape]);reduced=mass[3:,3:]-mass[3:,:3]@np.linalg.solve(mass[:3,:3],mass[:3,3:])
    if np.linalg.eigvalsh(reduced).min()<=0:raise ValueError('Reduced joint mass must be positive definite')
    values={n:feature[n].astype(np.float32) for n in ('incidence','position_weights','jacobian_weights','point_origins','foot_incidence','radii','frequencies','momentum_readout')}
    values.update(motor_A=source['motor_A'].astype(np.float32),motor_B=source['motor_B'].astype(np.float32),
        inverse_gear=(1/model.actuator_gear[:,0]).astype(np.float32),damping_over_gear=(model.dof_damping[3:]/model.actuator_gear[:,0]).astype(np.float32),
        inverse_reduced_mass=np.linalg.inv(reduced).astype(np.float32),activation_constants=np.array([.05,.01,2*np.finfo(np.float32).eps],np.float32))
    root=Path('benchmarks/weight_programming_sol61');output=root/'programmed_touchdown_alignment_v1.json';artifact=output.with_suffix('.npz')
    np.savez_compressed(artifact,format=np.array('programmed_touchdown_alignment_v1'),**values)
    env_prep_ms=(time.perf_counter()-env_start)*1000
    library,build=build_kernel(artifact);reference=NumpyAlignmentPolicy(artifact);actor=CompiledAlignmentPolicy(artifact,library)
    recorded=saved['programmed_spoke_feedback_v1']['replay_states'][:,1:];indices=np.linspace(0,len(recorded)-1,128,dtype=int)
    t=time.perf_counter();ref=[];compiled=[]
    for i in indices:ref.append(reference(recorded[i]).copy());compiled.append(actor(recorded[i]).copy())
    difference=np.asarray(compiled)-np.asarray(ref)
    report=dict(protocol='One720-decision original restored-postcontact rotor replay with fixed touchdown alignment; not a reset return',budget_ms=250,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sources={n:dict(path=str(paths[n]),sha256=hashlib.sha256(blob).hexdigest()) for n,blob in contents.items()},
        original_qshape=shape.tolist(),initial_state=initial.tolist(),
        architecture=dict(scalar_entries=sum(v.size for v in values.values()),nonzero_entries=sum(np.count_nonzero(v) for v in values.values())),
        runtime='Only fixed NPZ/C trig, dot/matrix arithmetic, analytic2x2 rank-dependent reciprocal and clamps; no physics query, optimizer, future rollout or clock',
        baseline='Exact original FF(A*Omega^2+B) + native D*qdot/gear, physically clipped; alignment is the sole change',
        alignment_rank_protocol='tol=2*eps32*lambda_max; full inverse iflambda_min>tol, rank1 W/trace(W)^2 otherwise, rank0zero',
        mechanism_hypothesis='Prealign incoming material velocity to reduce impact loss. Avoiding contact can also remove necessary support impulse; no causal success assumed.',
        offline_reduced_mass=reduced.tolist(),build=build,
        preparation=dict(numpy_ctypes_import_ms=_IMPORT_MS,physics_import_ms=physics_import_ms,environment_and_weight_preparation_ms=env_prep_ms,total_ms=(time.perf_counter()-prep)*1000),
        parity=dict(states=128,source='saved programmed_spoke_feedback_v1 actual native trajectory',max_action_abs=float(abs(difference).max()),rms=float(np.sqrt(np.mean(difference**2))),ms=(time.perf_counter()-t)*1000),
        diagnostic_columns=['rear_gap','rear_vx','rear_vz','rear_beta','rear_loaded','rear_incoming','rear_weight','rear_rank','rear_Fx','rear_Fz','front_gap','front_vx','front_vz','front_beta','front_loaded','front_incoming','front_weight','front_rank','front_Fx','front_Fz','Hy','COMz','COMvx','COMvz','requested_align_power','postclip_marginal_power','tau0','tau1','tau2','tau3','tau4','tau5','I_COM','max_requested_torque'])
    states=[];commands=[];rewards=[];works=[];dampworks=[];alignworks=[];diagnostics=[];timings=[];energy_rows=[];firstcontact=None;contact_after=[]
    warm=time.perf_counter();deadline=warm+.245
    try:
        if abs(difference).max()>1e-4:report['status']='parity_requires_review_no_replay';return
        mujoco.mj_resetData(model,data);data.qpos[:],data.qvel[:]=initial[:9],initial[9:];mujoco.mj_forward(model,data)
        initialenergy=energy(model,data);report['initial_native_energy']=initialenergy.tolist()
        gear=model.actuator_gear[:,0].copy();damping=model.dof_damping[3:].copy();force=np.empty(6)
        for tick in range(720):
            if time.perf_counter()>deadline:report['status']='wall_budget_partial_replay';break
            state=np.r_[data.qpos,data.qvel].copy();states.append(state)
            t=time.perf_counter_ns();command=actor(state[1:]);timings.append((time.perf_counter_ns()-t)/1000)
            diagnostic=actor.diagnostics.copy();diagnostics.append(diagnostic);commands.append(command.copy())
            raw32=state[1:].astype(np.float32);base=np.clip(values['motor_A']*raw32[10]*raw32[10]+values['motor_B']+values['damping_over_gear']*raw32[11:17],-1,1)
            if not np.isfinite(command).all():report['status']='nonfinite_action';break
            data.ctrl[:]=command;x0=data.qpos[0];work=loss=alignwork=0.
            for substep in range(5):
                jointbefore=data.qpos[3:].copy();vbefore=data.qvel.copy();pre=np.r_[data.qpos,data.qvel].copy() if firstcontact is None else None
                mujoco.mj_step(model,data);delta=data.qpos[3:]-jointbefore
                work+=float((gear*command)@delta);loss+=float((-damping*data.qvel[3:])@delta);alignwork+=float((gear*(command-base))@delta)
                loaded=[]
                if firstcontact is None or len(contact_after)<20:
                    for k,c in enumerate(data.contact):
                        mujoco.mj_contactForce(model,data,k,force)
                        if force[0]>1e-6:loaded.append(dict(geoms=[int(c.geom1),int(c.geom2)],names=[model.geom(c.geom1).name,model.geom(c.geom2).name],distance=float(c.dist),force=force.copy().tolist()))
                    if firstcontact is None and loaded:firstcontact=dict(decision=tick,native_substep=substep,time=(tick*5+substep)*model.opt.timestep,contacts=loaded,
                        before_state=pre.tolist(),after_state=np.r_[data.qpos,data.qvel].tolist(),joint_velocity_kick=(data.qvel[3:]-vbefore[3:]).tolist(),root_constraint_force=data.qfrc_constraint[:3].tolist())
                    if firstcontact is not None and len(contact_after)<20:contact_after.append(dict(decision=tick,substep=substep,contacts=loaded,joint_velocity=data.qvel[3:].tolist()))
            works.append(work);dampworks.append(loss);alignworks.append(alignwork)
            rewards.append(float((data.qpos[0]-x0)/.05-.1*command@command))
            if tick%12==11:energy_rows.append(dict(decision=tick+1,energy=energy(model,data).tolist(),cumulative_work=float(sum(works)),cumulative_damping_work=float(sum(dampworks)),cumulative_align_work=float(sum(alignworks))))
        else:report['status']='720_uninterrupted_fixed_policy_decisions_completed'
        finalenergy=energy(model,data);finalstate=np.r_[data.qpos,data.qvel];com=geometry.total_com(data.qpos,order=1)
        h=geometry.centroidal_connection(data.qpos)@data.qvel
        report['final']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])) if rewards else None,late_pace=float(np.mean(rewards[-120:])) if rewards else None,
            total_turns=float((data.qpos[2]-initial[2])/(2*np.pi)),root_vx=float(data.qvel[0]),COMvelocity=(com.jacobian@data.qvel).tolist(),root_omega=float(data.qvel[2]),Hy=float(h),
            shape_rms=float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))),native_energy=finalenergy.tolist(),energy_change=float(finalenergy.sum()-initialenergy.sum()),
            motor_work=float(sum(works)),implicit_euler_damping_work=float(sum(dampworks)),actual_alignment_marginal_work=float(sum(alignworks)),
            saturation_fraction=float(np.mean(abs(np.asarray(commands))>=1-1e-7)))
        dg=np.asarray(diagnostics);report['activation']=dict(rear_mean_weight=float(dg[:,6].mean()),front_mean_weight=float(dg[:,16].mean()),
            requested_align_power_mean=float(dg[:,24].mean()),postclip_marginal_power_mean=float(dg[:,25].mean()))
        report['first_native_contact']=firstcontact;report['first_contact_twenty_native_steps']=contact_after;report['periodic_energy_work']=energy_rows
        report['inference']=dict(median_us=float(np.median(timings)),p95_us=float(np.percentile(timings,95)),total_ms=float(sum(timings)/1000))
    finally:
        report['warm_native_ms']=(time.perf_counter()-warm)*1000
        np.savez_compressed(artifact,format=np.array('programmed_touchdown_alignment_v1'),**values,initial_state=initial,original_qshape=shape,
            native_states=np.asarray(states),actions=np.asarray(commands),rewards=np.asarray(rewards),motor_work=np.asarray(works),damping_work=np.asarray(dampworks),
            alignment_marginal_work=np.asarray(alignworks),diagnostics=np.asarray(diagnostics),inference_us=np.asarray(timings),final_state=np.r_[data.qpos,data.qvel],
            parity_saved_indices=indices,parity_reference=np.asarray(ref),parity_compiled=np.asarray(compiled))
        report['artifact_sha256']=hashlib.sha256(artifact.read_bytes()).hexdigest();report['warm_through_artifact_ms']=(time.perf_counter()-warm)*1000
        output.write_text(json.dumps(report,indent=2)+'\n');env.close();print(json.dumps({k:v for k,v in report.items() if k not in ('periodic_energy_work','first_contact_twenty_native_steps')},indent=2))


if __name__=='__main__':main()
