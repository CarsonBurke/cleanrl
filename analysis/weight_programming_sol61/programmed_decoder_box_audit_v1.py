"""Offline causal test of clip-after-decoder versus the exact bounded readout.

One fixed standing D/nominal/ridge and one previously recorded desired momentum
increment define both actions. Native five-step counterfactuals at the canonical
prototype and the first meaningfully standing-gated reset observation test
transfer. BVLS is diagnostic OFFLINE only; no deployed actor or episode changes.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry
from analysis.weight_programming_sol61.programmed_contact_decoder_v1 import momenta,advance


def main():
    root=Path('benchmarks/weight_programming_sol61')
    paths={name:root/(name+'.npz') for name in ('programmed_contact_decoder_v1','programmed_decoder_policy_v1')}
    contents={name:path.read_bytes() for name,path in paths.items()}
    saved={name:np.load(io.BytesIO(blob),allow_pickle=False) for name,blob in contents.items()}
    decoder,episode=saved['programmed_contact_decoder_v1'],saved['programmed_decoder_policy_v1']
    standing=np.flatnonzero(episode['gate_diagnostics'][:,1]>.5)
    if not len(standing):raise ValueError('No recorded standing gate above0.5')
    index=int(standing[0])
    goal=episode['gate_diagnostics'][index,13:16].copy()
    d=decoder['physical_half_D'][0].copy()
    nominal=decoder['nominal_dy'][0].copy()
    unom=decoder['nominal_commands'][0].copy()
    ridge=float(decoder['regularization'][0])
    k,b=decoder['decoder_weights'][0],decoder['decoder_bias'][0]
    clipped=np.clip(k@goal.astype(np.float32)+b,-1,1).astype(np.float32)
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter()
    augmented=np.vstack((d,np.sqrt(ridge)*np.eye(6)))
    target=np.r_[goal-nominal,np.zeros(6)]
    norms=np.linalg.norm(augmented,axis=0)
    if np.any(norms<=0):raise ValueError('Invalid bounded-decoder curvature')
    scaled=augmented/norms
    lower,upper=(-1-unom)*norms,(1-unom)*norms
    answer=lsq_linear(scaled,target,bounds=(lower,upper),method='bvls',tol=1e-12,max_iter=100)
    z=answer.x
    gradient=scaled.T@(scaled@z-target)
    projected=z-np.clip(z-gradient,lower,upper)
    relative=float(abs(projected).max()/max(1.,abs(z).max()+abs(scaled.T@target).max()))
    if not np.isfinite(relative) or relative>1e-10:
        raise ValueError(f'Bounded diagnostic solve failed relative KKT {relative}')
    exact=np.clip(unom+z/norms,-1,1).astype(np.float32)
    states=np.vstack((decoder['canonical_states'][0],np.r_[0.,episode['public_observations'][index]]))
    states[:,0]=0
    commands=np.vstack((clipped,exact,clipped,exact))
    initial=np.repeat(states,2,axis=0)
    geometry=PlanarGeometry(model)
    radius=float(decoder['reference_radius'])
    beforemomentum=momenta(geometry,initial,radius)
    following=advance(model,data,initial,commands)
    actual=momenta(geometry,following,radius)-beforemomentum
    report=dict(protocol='Offline fixed-box-readout counterfactual, not a runtime QP or new policy/episode',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        sources={name:dict(path=str(paths[name]),sha256=hashlib.sha256(blob).hexdigest()) for name,blob in contents.items()},
        observation_selection='First existing full-reset observation with standing gate>0.5, no reward selection',
        episode_observation_index=index,episode_gate_weights=episode['gate_diagnostics'][index,:4].tolist(),
        common_desired_dy=goal.tolist(),physical_output='[delta COM Px, delta COM Pz, delta physical centroidalHy/Rref]',
        reference_radius=radius,standing_D=d.tolist(),standing_nominal_dy=nominal.tolist(),nominal_command=unom.tolist(),
        ridge=ridge,bounded_solver=dict(method='Scaled stacked least-squares BVLS',relative_kkt=relative,iterations=answer.nit,status=answer.status),
        evaluations=[],blas_environment={name:os.environ.get(name) for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    for i,name in enumerate(('canonical_standing_prototype','actual_recorded_reset_observation')):
        row=dict(state_name=name,initial_state=states[i].tolist(),arms={})
        for arm,command,j in (('clip_after_unbounded_readout',clipped,2*i),('exact_bounded_readout',exact,2*i+1)):
            predicted=nominal+d@(command-unom)
            row['arms'][arm]=dict(command=command.tolist(),predicted_dy=predicted.tolist(),actual_dy=actual[j].tolist(),
                actual_delta_Hy=float(actual[j,2]*radius),predicted_target_distance=float(np.linalg.norm(predicted-goal)),
                actual_target_distance=float(np.linalg.norm(actual[j]-goal)),
                predicted_squared_residual_plus_ridge=float(np.square(predicted-goal).sum()+ridge*np.square(command-unom).sum()),
                command_squared_norm=float(command@command),saturation_count=int(np.sum(abs(command)>=1-1e-7)),
                final_state=following[j].tolist())
        old=row['arms']['clip_after_unbounded_readout'];new=row['arms']['exact_bounded_readout']
        row['predicted_distance_improvement']=old['predicted_target_distance']-new['predicted_target_distance']
        row['actual_distance_improvement']=old['actual_target_distance']-new['actual_target_distance']
        row['actual_bounded_improvement_transfers']=bool(row['actual_distance_improvement']>0)
        report['evaluations'].append(row)
    report['native_ms']=(time.perf_counter()-before)*1000
    report['status']='four_native_counterfactuals_complete'
    output=root/'programmed_decoder_box_audit_v1.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    env.close()


if __name__=='__main__':main()
