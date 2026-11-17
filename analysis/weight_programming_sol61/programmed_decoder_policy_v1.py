"""Fixed gated momentum readouts with compiled FK/COM/H observation features.

Runtime is immutable FP32 trig, linear readouts, clamping and expert mixing.
The contact decoders are compiled offline from native action authority; the air
expert is the fixed90-scalar programmed feedback circuit. No runtime model,
optimizer, future-state query, clock, or learned neural checkpoint is used.
The optional main validates128 saved states then evaluates one full seed1 reset.
"""
from __future__ import annotations

import time
_MODULE_IMPORT_START=time.perf_counter()
import ctypes
import hashlib
from pathlib import Path
import numpy as np
_MODULE_IMPORT_MS=(time.perf_counter()-_MODULE_IMPORT_START)*1000


SHAPES=dict(incidence=(7,7),position_weights=(10,14),jacobian_weights=(70,14),point_origins=(5,2),
    radii=(2,),frequencies=(21,6),momentum_readout=(43,7),constants=(9,),motor_A=(6,),motor_B=(6,),
    decoder_weights=(3,6,3),decoder_bias=(3,6),air_gain=(6,12),air_shape=(6,),reference_radius=(1,))


def load_weights(artifact):
    with np.load(artifact,allow_pickle=False) as saved:
        if str(saved['format'])!='programmed_decoder_policy_v1':
            raise ValueError('Unexpected fixed decoder policy format')
        values={name:np.ascontiguousarray(saved[name],dtype=np.float32) for name in SHAPES}
    for name,shape in SHAPES.items():
        if values[name].shape!=shape or not np.isfinite(values[name]).all():
            raise ValueError('Malformed fixed weight '+name)
    return values


def weight_digest(values):
    digest=hashlib.sha256()
    for name in SHAPES:
        digest.update(name.encode());digest.update(np.asarray(values[name],dtype='<f4').tobytes())
    return digest.hexdigest()


class NumpyDecoderPolicy:
    """NPZ/NumPy only; raw17 -> clipped actions and fixed diagnostic features."""
    def __init__(self,artifact):
        self.weights=load_weights(artifact)
        for name,value in self.weights.items():
            value.setflags(write=False);setattr(self,name,value)
        self.diagnostics=np.empty(16,np.float32)

    def __call__(self,raw):
        raw=np.asarray(raw,np.float32)
        angle=self.incidence@raw[1:8]
        features=np.r_[np.cos(angle),np.sin(angle)].astype(np.float32)
        points=(self.position_weights@features).reshape(5,2)+self.point_origins
        points[:,1]+=raw[0]
        jac=(self.jacobian_weights@features).reshape(5,2,7)
        velocity=jac@raw[10:17]+raw[8:10]
        select=np.array([0 if points[0,1]<=points[1,1] else 1,2 if points[2,1]<=points[3,1] else 3])
        feet=points[select].copy();feet[:,1]-=self.radii
        phases=self.frequencies@raw[2:8]
        hfeatures=np.empty(43,np.float32);hfeatures[0]=1
        hfeatures[1::2],hfeatures[2::2]=np.cos(phases),np.sin(phases)
        connection=hfeatures@self.momentum_readout
        momentum=connection@raw[10:17]
        mass,gravity,targetv,targeth,period,swing,targetz,mu,lookahead=self.constants
        normal=mass*np.maximum(np.float32(0),gravity+np.float32(2)*(targetz-points[4,1]-velocity[4,1]*swing)/(swing*swing))
        horizontal=np.clip(mass*(targetv-velocity[4,0])/period,-mu*normal,mu*normal)
        torque=(targeth-momentum)/period
        dy=np.float32(.05)*np.array([horizontal,normal-mass*gravity,torque/self.reference_radius[0]],np.float32)
        band=self.radii+np.maximum(np.float32(0),-velocity[select,1])*lookahead
        beta=np.clip((band-feet[:,1])/band,np.float32(0),np.float32(1))
        contact=np.max(beta)
        spin=np.clip(momentum/targeth,np.float32(0),np.float32(1))
        probability=beta/beta.sum() if beta.sum()>0 else np.zeros(2,np.float32)
        alpha=np.array([np.float32(1)-contact,contact*(np.float32(1)-spin),
            contact*spin*probability[0],contact*spin*probability[1]],np.float32)
        expert=np.clip(np.einsum('kij,j->ki',self.decoder_weights,dy)+self.decoder_bias,-1,1)
        error=np.r_[raw[2:8]-self.air_shape,raw[11:17]].astype(np.float32)
        air=np.clip(self.motor_A*(raw[10]*raw[10])+self.motor_B+self.air_gain@error,-1,1)
        output=np.clip(alpha[0]*air+alpha[1:]@expert,-1,1).astype(np.float32)
        self.diagnostics[:4]=alpha;self.diagnostics[4:6]=beta
        self.diagnostics[6:13]=[momentum,points[4,1],velocity[4,0],velocity[4,1],horizontal,normal,torque]
        self.diagnostics[13:]=dy
        return output


C_GRAPH=r'''
static float dot(const float *a,const float *b,int n) {
    float x=0.0f;for(int j=0;j<n;++j)x+=a[j]*b[j];return x;
}
static float clip(float x,float low,float high){return fminf(fmaxf(x,low),high);}
void decoder_action(const float *raw,float *output,float *diagnostic){
    float feature[14],position[10],jacobian[70],velocity[10];
    for(int l=0;l<7;++l){float angle=dot(w_incidence+7*l,raw+1,7);feature[l]=cosf(angle);feature[l+7]=sinf(angle);}
    for(int row=0;row<10;++row){position[row]=dot(w_position_weights+14*row,feature,14)+w_point_origins[row];if(row%2)position[row]+=raw[0];}
    for(int row=0;row<70;++row)jacobian[row]=dot(w_jacobian_weights+14*row,feature,14);
    for(int row=0;row<10;++row)velocity[row]=dot(jacobian+7*row,raw+10,7)+raw[8+row%2];
    int select[2]={position[1]<=position[3]?0:1,position[5]<=position[7]?2:3};
    float hfeature[43],connection[7];hfeature[0]=1.0f;
    for(int k=0;k<21;++k){float angle=dot(w_frequencies+6*k,raw+2,6);hfeature[2*k+1]=cosf(angle);hfeature[2*k+2]=sinf(angle);}
    for(int j=0;j<7;++j){connection[j]=0;for(int k=0;k<43;++k)connection[j]+=hfeature[k]*w_momentum_readout[7*k+j];}
    float momentum=dot(connection,raw+10,7);
    float mass=w_constants[0],gravity=w_constants[1],targetv=w_constants[2],targeth=w_constants[3];
    float period=w_constants[4],swing=w_constants[5],targetz=w_constants[6],mu=w_constants[7],lookahead=w_constants[8];
    float normal=mass*fmaxf(0.0f,gravity+2.0f*(targetz-position[9]-velocity[9]*swing)/(swing*swing));
    float horizontal=clip(mass*(targetv-velocity[8])/period,-mu*normal,mu*normal);
    float torque=(targeth-momentum)/period;
    float dy[3]={.05f*horizontal,.05f*(normal-mass*gravity),.05f*torque/w_reference_radius[0]};
    float beta[2];
    for(int f=0;f<2;++f){float footz=position[2*select[f]+1]-w_radii[f];float band=w_radii[f]+fmaxf(0.0f,-velocity[2*select[f]+1])*lookahead;beta[f]=clip((band-footz)/band,0,1);}
    float contact=fmaxf(beta[0],beta[1]),spin=clip(momentum/targeth,0,1),sum=beta[0]+beta[1];
    float probability[2]={sum>0?beta[0]/sum:0,sum>0?beta[1]/sum:0};
    float alpha[4]={1-contact,contact*(1-spin),contact*spin*probability[0],contact*spin*probability[1]};
    float error[12];for(int j=0;j<6;++j){error[j]=raw[j+2]-w_air_shape[j];error[j+6]=raw[j+11];}
    for(int j=0;j<6;++j){
        float air=clip(w_motor_A[j]*(raw[10]*raw[10])+w_motor_B[j]+dot(w_air_gain+12*j,error,12),-1,1);
        float command=alpha[0]*air;
        for(int k=0;k<3;++k){float expert=clip(w_decoder_bias[6*k+j]+dot(w_decoder_weights+18*k+3*j,dy,3),-1,1);command+=alpha[k+1]*expert;}
        output[j]=clip(command,-1,1);
    }
    for(int j=0;j<4;++j)diagnostic[j]=alpha[j];diagnostic[4]=beta[0];diagnostic[5]=beta[1];
    diagnostic[6]=momentum;diagnostic[7]=position[9];diagnostic[8]=velocity[8];diagnostic[9]=velocity[9];
    diagnostic[10]=horizontal;diagnostic[11]=normal;diagnostic[12]=torque;
    for(int j=0;j<3;++j)diagnostic[13+j]=dy[j];
}
'''


def emit_c(values):
    chunks=['/* Immutable programmed decoder graph; generated FP32 weights, no fast-math. */\n#include <math.h>\n']
    for name in SHAPES:
        array=values[name].ravel()
        lines=[', '.join(float(v).hex()+'f' for v in array[start:start+8]) for start in range(0,len(array),8)]
        chunks.append('static const float w_'+name+'['+str(len(array))+']={\n'+',\n'.join(lines)+'\n};\n')
    chunks.append('const char *decoder_weights_sha256(void){return "'+weight_digest(values)+'";}\n')
    chunks.append(C_GRAPH)
    return ''.join(chunks)


def build_kernel(artifact):
    import subprocess
    start=time.perf_counter()
    values=load_weights(artifact);source=emit_c(values)
    code=Path(__file__).with_suffix('.c');code.write_text(source)
    compiler=subprocess.run(['cc','--version'],check=True,text=True,capture_output=True).stdout.splitlines()[0]
    flags=['-O3','-std=c99','-shared','-fPIC','-ffp-contract=off']
    key=hashlib.sha256((source+compiler+repr(flags)).encode()).hexdigest()
    cache=Path('.cache/weight_programming_sol61/programmed_decoder_policy_v1')/key
    cache.mkdir(parents=True,exist_ok=True);library=cache/'kernel.so'
    command=['cc',*flags,str(code.resolve()),'-o',str(library.resolve()),'-lm']
    cached=library.exists();compile_start=time.perf_counter()
    if not cached:subprocess.run(command,check=True,capture_output=True,text=True)
    return library,dict(compiler=compiler,command=command,cached=cached,cache_key=key,
        compiler_ms=(time.perf_counter()-compile_start)*1000,offline_tooling_ms=(time.perf_counter()-start)*1000,
        C_source_sha256=hashlib.sha256(source.encode()).hexdigest(),library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),fast_math=False)


class CompiledDecoderPolicy:
    """Runtime only NPZ/ctypes/NumPy; permanent input/output/diagnostic buffers."""
    def __init__(self,artifact,library):
        self._library=ctypes.CDLL(str(Path(library).resolve()))
        identity=self._library.decoder_weights_sha256;identity.argtypes=[];identity.restype=ctypes.c_char_p
        if identity().decode()!=weight_digest(load_weights(artifact)):raise ValueError('NPZ/C weight identity mismatch')
        pointer=ctypes.POINTER(ctypes.c_float)
        self._action=self._library.decoder_action;self._action.argtypes=[pointer,pointer,pointer];self._action.restype=None
        self._input=np.empty(17,np.float32);self.output=np.empty(6,np.float32);self.diagnostics=np.empty(16,np.float32)
        self._pointers=[x.ctypes.data_as(pointer) for x in (self._input,self.output,self.diagnostics)]

    def __call__(self,raw):
        np.copyto(self._input,np.asarray(raw),casting='unsafe')
        self._action(*self._pointers)
        return self.output


def main():
    import json
    import io
    start=time.perf_counter()
    root=Path('benchmarks/weight_programming_sol61')
    sources={name:root/(name+'.npz') for name in ('programmed_rotary_stance_v2','programmed_contact_decoder_v1','programmed_spoke_feedback_v1')}
    contents={name:path.read_bytes() for name,path in sources.items()}
    source_values={name:np.load(io.BytesIO(blob),allow_pickle=False) for name,blob in contents.items()}
    feature=source_values['programmed_rotary_stance_v2'];decoder=source_values['programmed_contact_decoder_v1'];air=source_values['programmed_spoke_feedback_v1']
    decoder_report=json.loads(sources['programmed_contact_decoder_v1'].with_suffix('.json').read_text())
    names=[x['name'] for x in decoder_report['experts']]
    order=[names.index(name) for name in ('canonical_standing_incoming','original_rotary_bfoot_incoming','original_rotary_ffoot_incoming')]
    values={name:feature[name].astype(np.float32) for name in ('incidence','position_weights','jacobian_weights','point_origins','radii','frequencies','momentum_readout','constants')}
    values.update(motor_A=air['motor_A'],motor_B=air['motor_B'],air_gain=air['gain'],air_shape=air['qshape'],
        decoder_weights=decoder['decoder_weights'][order],decoder_bias=decoder['decoder_bias'][order],reference_radius=np.array([decoder['reference_radius']],np.float32))
    output=root/'programmed_decoder_policy_v1.json';artifact=output.with_suffix('.npz')
    np.savez_compressed(artifact,format=np.array('programmed_decoder_policy_v1'),**values)
    reference=NumpyDecoderPolicy(artifact)
    library,build=build_kernel(artifact)
    actor=CompiledDecoderPolicy(artifact,library)
    import_start=time.perf_counter()
    import gymnasium
    import mujoco
    physics_import_ms=(time.perf_counter()-import_start)*1000
    envstart=time.perf_counter();env=gymnasium.make('HalfCheetah-v4');raw,_=env.reset(seed=1)
    envprep_ms=(time.perf_counter()-envstart)*1000
    savedstates=feature['public_observations']
    parity_source=sources['programmed_rotary_stance_v2']
    if savedstates.ndim!=2 or savedstates.shape[0]<128:
        parity_source=root/'programmed_rotary_stance_v1.npz'
        with np.load(parity_source,allow_pickle=False) as recorded:
            savedstates=recorded['public_observations'].copy()
    if savedstates.ndim!=2 or savedstates.shape[1]!=17 or len(savedstates)<128:
        raise ValueError('Need128 actual saved public observations for parity')
    indices=np.linspace(0,len(savedstates)-1,128,dtype=int)
    report=dict(protocol='One complete ordinary seed1 HalfCheetah-v4 reset with fixed decoder gates; exploratory singleton, not heldout',
        seed=1,budget_ms=250,status='prepared',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sources={name:dict(path=str(sources[name]),sha256=hashlib.sha256(blob).hexdigest()) for name,blob in contents.items()},
        source_decoder_expert_order=names,deployed_expert_order=['standing','rear','front'],source_expert_reorder=order,
        parity_observation_source=dict(path=str(parity_source),sha256=hashlib.sha256(parity_source.read_bytes()).hexdigest()),
        source_standing_local_validation_relative_error=decoder_report['experts'][0]['validation_relative_prediction_error'],
        source_neural_policy=False,causal_scope='Tests one new head; outcome does not establish the cause of earlier rotary-controller failure.',
        runtime='Only immutable NPZ/C FP32 trig/dot/arithmetic/clipping. No model, simulator, optimizer, future state, external clock or mutable phase inside actor.',
        gate_diagnostic_columns=['air','standing','rear','front','beta_rear','beta_front','Hy','COMz','COMvx','COMvz','Fx','Fz','tau','dyPx','dyPz','dyHy_over_R'],
        build=build,preparation=dict(module_numpy_ctypes_import_ms=_MODULE_IMPORT_MS,physics_import_ms=physics_import_ms,
            env_construction_reset_ms=envprep_ms,preparation_total_ms=(time.perf_counter()-start)*1000),
        architecture=dict(deployed_scalar_entries=sum(v.size for v in values.values()),nonzero_entries=sum(np.count_nonzero(v) for v in values.values()),
            contact_readout_scalars=72,air_circuit_scalars=90),initial_raw17=raw.tolist())
    if output.exists():
        previous=json.loads(output.read_text())
        if previous.get('status')=='prepared' and not previous.get('parity'):
            report['earlier_preparation_failure']=dict(reason='V2 source artifact had zero observations; no parity or episode ran. Resolved using399 actual v1 observations.',cold_build=previous.get('build'),cold_preparation=previous.get('preparation'))
    observations=[];actions=[];rewards=[];run_rewards=[];control_rewards=[];timings=[];gate=[];forensics=[];native=[];firststeps=[]
    parityref=[];parityc=[];paritygate=[]
    warm=time.perf_counter();deadline=warm+.245
    try:
        for index in indices:
            x=savedstates[index]
            parityref.append(reference(x));rd=reference.diagnostics.copy()
            parityc.append(actor(x).copy());paritygate.append(actor.diagnostics-rd)
        difference=np.asarray(parityc)-np.asarray(parityref)
        report['parity']=dict(states=128,selection='Uniform actual saved observation indices, independent of reward; explicit source recorded',
            max_action_abs=float(abs(difference).max()),action_rms=float(np.sqrt(np.mean(difference**2))),
            max_diagnostic_abs=float(abs(np.asarray(paritygate)).max()),warm_ms=(time.perf_counter()-warm)*1000,
            selected_indices=indices.tolist())
        if abs(difference).max()>1e-4:
            report['status']='parity_requires_review_no_episode'
            return
        episode=time.perf_counter()
        model,data=env.unwrapped.model,env.unwrapped.data
        force=np.empty(6)
        for tick in range(1000):
            if time.perf_counter()>deadline:
                report['status']='wall_budget_partial_episode'
                break
            observations.append(raw.copy());native.append(np.r_[data.qpos,data.qvel].copy())
            t=time.perf_counter_ns();command=actor(raw);timings.append((time.perf_counter_ns()-t)/1000)
            diagnostic=actor.diagnostics.copy();gate.append(diagnostic)
            if not np.isfinite(command).all():
                report['status']='nonfinite_action';observations.pop();native.pop();break
            raw,reward,terminated,truncated,info=env.step(command)
            actions.append(command.copy());rewards.append(float(reward));run_rewards.append(float(info['reward_run']));control_rewards.append(float(info['reward_ctrl']))
            loaded=np.zeros(2);minimum=0.
            contacts=[]
            for k,c in enumerate(data.contact):
                minimum=min(minimum,float(c.dist));mujoco.mj_contactForce(model,data,k,force)
                for leg,name in enumerate(('bfoot','ffoot')):
                    if model.geom(name).id in (c.geom1,c.geom2):loaded[leg]+=force[0]
                if tick<12:contacts.append(dict(geoms=[int(c.geom1),int(c.geom2)],distance=float(c.dist),force=force.copy().tolist()))
            forensics.append(np.r_[data.qacc,data.qfrc_constraint,float(data.ncon),float(data.nefc),minimum,loaded])
            if tick<12:firststeps.append(dict(step=tick,observation=observations[-1].tolist(),action=actions[-1].tolist(),
                gates=diagnostic[:6].tolist(),body_momentum_height_velocity=diagnostic[6:10].tolist(),
                desired_force_torque=diagnostic[10:13].tolist(),requested_dy=diagnostic[13:].tolist(),
                next_observation=raw.tolist(),reward=float(reward),contacts=contacts))
            if terminated or (truncated and tick!=999):report['status']='early_environment_end';break
        else:report['status']='actual1000_decision_reset_completed'
        report['episode_wall_ms']=(time.perf_counter()-episode)*1000
        report['final']=dict(decisions=len(rewards),final_raw17=raw.tolist(),late_mean_reward=float(np.mean(rewards[-120:])) if rewards else None,
            late_mean_run_reward=float(np.mean(run_rewards[-120:])) if rewards else None,total_turns=float((raw[1]-report['initial_raw17'][1])/(2*np.pi)),
            saturation_fraction=float(np.mean(abs(np.asarray(actions))>=1-1e-7)) if actions else None)
        if len(rewards)==1000 and report['status']=='actual1000_decision_reset_completed':
            report['episodic_return']=float(sum(rewards));report['episode_run_reward']=float(sum(run_rewards));report['episode_control_reward']=float(sum(control_rewards))
        else:report['partial_accumulated_reward']=float(sum(rewards))
        gates=np.asarray(gate)
        report['gates']=dict(mean_weights=gates[:,:4].mean(0).tolist(),dominant_fraction=[float(np.mean(gates[:,:4].argmax(1)==i)) for i in range(4)],
            contact_availability_mean=float((1-gates[:,0]).mean()),beta_means=gates[:,4:6].mean(0).tolist()) if len(gates) else None
        report['inference']=dict(calls=len(timings),median_us=float(np.median(timings)) if timings else None,p95_us=float(np.percentile(timings,95)) if timings else None,
            total_ms=float(sum(timings)/1000),scope='Single-row ctypes/C actor including input FP32 copy and diagnostic feature output; no physics, no GPU comparison')
        report['first_twelve_steps']=firststeps
    finally:
        report['warm_parity_episode_ms']=(time.perf_counter()-warm)*1000
        report['budget_scope']='250ms warm calculation cap after separately measured imports, NPZ preparation, C compilation and environment construction/reset; includes128 NumPy/C parity checks and one full1000-decision reset with native forensics.'
        np.savez_compressed(artifact,format=np.array('programmed_decoder_policy_v1'),**values,
            public_observations=np.asarray(observations),native_states=np.asarray(native),actions=np.asarray(actions),rewards=np.asarray(rewards),
            run_rewards=np.asarray(run_rewards),control_rewards=np.asarray(control_rewards),inference_us=np.asarray(timings),gate_diagnostics=np.asarray(gate),
            native_forensics=np.asarray(forensics),parity_saved_indices=indices,parity_reference_actions=np.asarray(parityref),parity_compiled_actions=np.asarray(parityc),final_raw17=raw)
        report['artifact_sha256']=hashlib.sha256(artifact.read_bytes()).hexdigest()
        report['warm_through_final_artifact_ms']=(time.perf_counter()-warm)*1000
        output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print(json.dumps({k:v for k,v in report.items() if k!='first_twelve_steps'},indent=2))


if __name__=='__main__':main()
