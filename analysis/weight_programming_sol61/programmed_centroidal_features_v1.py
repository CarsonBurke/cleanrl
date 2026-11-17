"""Algebraically compiled centroidal features with a NumPy-only runtime.

Seven body orientations produce21 relative joint-angle frequencies. A fixed
constant/cos/sin layer and fixed linear readout return physical centroidal
inertia plus six joint-momentum coefficients. Compilation and validation live
in offline functions; importing or forwarding the runtime never loads physics.
"""
from __future__ import annotations

import numpy as np


class ProgrammedCentroidalFeatures:
    """NPZ + NumPy only: joint6 -> connection7, H, H/I, and analytic dI/dq.

    connection outputs [I_COM_y,c_bthigh,c_bshin,c_bfoot,c_fthigh,c_fshin,c_ffoot].
    angular_velocity inputs use [root_omega,six_joint_velocities]. World pitch,
    translation, time, environment state, and a model are not runtime inputs.
    """
    def __init__(self, artifact, dtype=np.float64):
        self.dtype=np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float64),np.dtype(np.float32)):
            raise ValueError('Use FP64 or FP32 arithmetic')
        with np.load(artifact,allow_pickle=False) as saved:
            if str(saved['format'])!='programmed_centroidal_features_v1':
                raise ValueError('Unexpected fixed-feature artifact format')
            self.frequencies=saved['frequencies'].astype(self.dtype,copy=True)
            self.readout=saved['readout'].astype(self.dtype,copy=True)
        if self.frequencies.ndim!=2 or self.frequencies.shape[1]!=6 or self.readout.shape!=(1+2*len(self.frequencies),7):
            raise ValueError('Malformed fixed centroidal weights')
        self.frequencies.setflags(write=False);self.readout.setflags(write=False)

    def _angles(self,joint_positions):
        joints=np.asarray(joint_positions,dtype=self.dtype)
        if joints.ndim<1 or joints.shape[-1]!=6:
            raise ValueError('Joint positions must end in six coordinates')
        return joints@self.frequencies.T

    def features(self,joint_positions):
        angles=self._angles(joint_positions)
        output=np.empty((*angles.shape[:-1],1+2*len(self.frequencies)),dtype=self.dtype)
        output[...,0]=1
        output[...,1::2]=np.cos(angles)
        output[...,2::2]=np.sin(angles)
        return output

    def connection(self,joint_positions):
        return self.features(joint_positions)@self.readout

    def inertia_gradient(self,joint_positions):
        angles=self._angles(joint_positions)
        derivative=-np.sin(angles)*self.readout[1::2,0]+np.cos(angles)*self.readout[2::2,0]
        return derivative@self.frequencies

    def momentum(self,joint_positions,angular_velocity):
        velocity=np.asarray(angular_velocity,dtype=self.dtype)
        if velocity.ndim<1 or velocity.shape[-1]!=7:
            raise ValueError('Velocity must contain root omega and six joint velocities')
        return np.sum(self.connection(joint_positions)*velocity,axis=-1)

    def forward(self,joint_positions,angular_velocity):
        connection=self.connection(joint_positions)
        velocity=np.asarray(angular_velocity,dtype=self.dtype)
        if velocity.ndim<1 or velocity.shape[-1]!=7:
            raise ValueError('Velocity must contain root omega and six joint velocities')
        momentum=np.sum(connection*velocity,axis=-1)
        return dict(connection=connection,inertia=connection[...,0],momentum=momentum,
                    coherent_omega=momentum/connection[...,0])


def compile_parameters(geometry):
    """Direct physical sums only: no data fitting, regression, or optimization."""
    points=geometry._com_points
    incidence=geometry.angular_jacobian[1:,2:].copy()
    if incidence.shape!=(7,7) or not np.array_equal(incidence[:,0],np.ones(7)):
        raise ValueError('Expected seven articulated orientations sharing root pitch')
    if not np.allclose(points.constant[1:],points.constant[1],atol=1e-12,rtol=0):
        raise ValueError('Noncommon body constants would need another orientation group')
    if not np.allclose(points.translation[1:],points.translation[1],atol=1e-12,rtol=0):
        raise ValueError('All physical bodies must share the root translations')
    masses=geometry.mass[1:].copy()
    offsets=np.zeros((7,7,2))
    for body in range(7):
        for term in range(points.offset.shape[1]):
            offset=points.offset[body+1,term]
            if np.linalg.norm(offset)==0:continue
            nu=points.angle[body+1,term,2:]
            matches=np.flatnonzero(np.all(incidence==nu,axis=1))
            if len(matches)!=1:raise ValueError('Unrecognized COM orientation incidence')
            angle=points.bias[body+1,term];c,s=np.cos(angle),np.sin(angle)
            offsets[body,matches[0]]+=[c*offset[0]+s*offset[2],-s*offset[0]+c*offset[2]]
    # a_bl are mass-centered BEFORE pair products. Root translation and the
    # common body-origin offset then disappear algebraically, not numerically.
    offsets-=np.einsum('b,blc->lc',masses/masses.sum(),offsets)[None]
    constant=np.einsum('b,bi->i',geometry.inertia_yy[1:],incidence)
    diagonal=np.einsum('b,blc,blc->l',masses,offsets,offsets)
    constant+=diagonal@incidence
    modes={};pairs=[];pair_cosine=[];pair_sine=[]
    for left in range(7):
        for right in range(left+1,7):
            a,b=offsets[:,left],offsets[:,right]
            cosine=float(np.einsum('b,bc,bc->',masses,a,b))
            # Delta=phi_left-phi_right and R_y maps(x,z) to(cx+sz,-sx+cz).
            # Therefore S=a_left,z*a_right,x-a_left,x*a_right,z. Example:
            # a_left=(1,0),a_right=(0,1) gives dot=-sin(Delta), fixing the sign.
            sine=float(np.sum(masses*(a[:,1]*b[:,0]-a[:,0]*b[:,1])))
            difference=incidence[left]-incidence[right]
            if difference[0]!=0:raise ValueError('A world-pitch frequency failed to cancel')
            frequency=difference[1:]
            nonzero=np.flatnonzero(frequency)
            sign=1 if not len(nonzero) or frequency[nonzero[0]]>0 else -1
            frequency=frequency*sign
            output_direction=incidence[left]+incidence[right]
            if not len(nonzero):
                constant+=cosine*output_direction
            else:
                key=tuple(int(value) for value in frequency)
                mode=modes.setdefault(key,np.zeros((2,7)))
                mode[0]+=cosine*output_direction
                mode[1]+=sign*sine*output_direction
            pairs.append([left,right]);pair_cosine.append(cosine);pair_sine.append(sine)
    frequencies=np.array(sorted(modes),dtype=np.int8)
    readout=np.vstack((constant,*[modes[tuple(key)] for key in frequencies]))
    return dict(format=np.asarray('programmed_centroidal_features_v1'),frequencies=frequencies,readout=readout,
                orientation_incidence=incidence,centered_offsets=offsets,body_masses=masses,
                body_inertia_yy=geometry.inertia_yy[1:],pair_indices=np.asarray(pairs,dtype=np.int8),
                pair_cosine=np.asarray(pair_cosine),pair_sine=np.asarray(pair_sine))


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path
    import time
    import gymnasium
    from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/programmed_centroidal_features_v1.npz'))
    p.add_argument('--states',type=Path,default=Path('benchmarks/weight_programming_sol61/native_spoke_replay_v2.npz'))
    p.add_argument('--budget-ms',type=float,default=250.)
    args=p.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('Native build/parity budget must lie in(0,250]ms')
    before=time.perf_counter();env=None
    report=dict(protocol='Algebraic fixed trigonometric weight compilation and batched geometry parity on recorded exploratory states plus fixed configuration variations; no actor replay or benchmark claim',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                states_sha256=hashlib.sha256(args.states.read_bytes()).hexdigest(),budget_ms=args.budget_ms,status='started',
                fitting=False,training=False,physical_inertia_excludes_armature=True)
    try:
        env=gymnasium.make('HalfCheetah-v4');geometry=PlanarGeometry(env.unwrapped.model)
        weights=compile_parameters(geometry)
        np.savez_compressed(args.artifact,**weights)
        circuit64=ProgrammedCentroidalFeatures(args.artifact,np.float64)
        circuit32=ProgrammedCentroidalFeatures(args.artifact,np.float32)
        with np.load(args.states) as saved:
            trace=saved['replay_states'];source_shape=saved['qshape'];source_air_A=saved['motor_A']
        q=trace[:,:9];velocity=trace[:,9:]
        extra=np.array([q[0],q[0],q[len(q)//2],q[-1],np.zeros(9),q[0]])
        extra[0,3:]+=[.1,-.2,.15,-.1,.08,-.12]
        extra[1,3:]+= [-.4,.3,-.2,.25,-.15,.35]
        extra[2,2]+=2.7;extra[2,0]+=100.;extra[2,1]-=.2
        extra[3,3:]+=[.12,.17,-.09,.14,-.19,.21]
        extra[5,3:]=[1.4,-1.1,.7,-1.2,.9,-.6]
        q=np.vstack((q,extra));velocity=np.vstack((velocity,np.tile([.8,-.6,1.7,-2.1,.8,1.2,-.5,1.1,-.3],(len(extra),1))))
        reference=geometry.centroidal_connection(q)[:,2:]
        exact_H=np.einsum('ni,ni->n',reference,velocity[:,2:])
        body=geometry.body_coms(q,order=1)
        com=np.einsum('b,nbc->nc',geometry.mass/geometry.total_mass,body.position)
        com_jac=np.einsum('b,nbci->nci',geometry.mass/geometry.total_mass,body.jacobian)
        relative=body.position-com[:,None]
        relative_jac=body.jacobian-com_jac[:,None]
        gradient=2*np.einsum('b,nbc,nbci->ni',geometry.mass,relative,relative_jac)[:,3:]
        c64=circuit64.connection(q[:,3:]);g64=circuit64.inertia_gradient(q[:,3:]);h64=circuit64.momentum(q[:,3:],velocity[:,2:])
        c32=circuit32.connection(q[:,3:]);g32=circuit32.inertia_gradient(q[:,3:]);h32=circuit32.momentum(q[:,3:],velocity[:,2:])
        quantized=q.copy();quantized[:,3:]=q[:,3:].astype(np.float32)
        quantized_reference=geometry.centroidal_connection(quantized)[:,2:]
        report['architecture']=dict(relative_frequencies=len(weights['frequencies']),trig_features=2*len(weights['frequencies']),
                                     total_features=1+2*len(weights['frequencies']),outputs=7,
                                     input_frequency_matrix_shape=list(weights['frequencies'].shape),readout_shape=list(weights['readout'].shape),
                                     stored_frequency_scalars=int(weights['frequencies'].size),stored_readout_scalars=int(weights['readout'].size),
                                     nonzero_readout_scalars=int(np.count_nonzero(weights['readout'])),
                                     world_pitch_frequencies=0,derivative_uses_same_weights=True,
                                     runtime_dependencies='NumPy and the NPZ only; no geometry, MuJoCo, environment, solver, or learned parameters in forward')
        report['validation']=dict(recorded_states=len(trace),fixed_variations=len(extra),total_states=len(q),
                                   FP64_connection_max_abs=float(abs(c64-reference).max()),FP64_H_max_abs=float(abs(h64-exact_H).max()),
                                   FP64_inertia_gradient_max_abs=float(abs(g64-gradient).max()),
                                   FP32_connection_vs_full_precision_input_max_abs=float(abs(c32-reference).max()),
                                   FP32_connection_vs_same_quantized_input_max_abs=float(abs(c32-quantized_reference).max()),
                                   FP32_H_max_abs=float(abs(h32-exact_H).max()),FP32_inertia_gradient_max_abs=float(abs(g32-gradient).max()),
                                   minimum_compiled_inertia=float(c64[:,0].min()))
        predicted_air_A=-.5*circuit64.inertia_gradient(source_shape)/np.asarray(env.unwrapped.model.actuator_gear)[:,0]
        report['cached_native_air_coefficient_check']=dict(derived_A=predicted_air_A.tolist(),stored_native_FP32_A=source_air_A.tolist(),
                                                         max_abs=float(abs(predicted_air_A-source_air_A).max()),
                                                         formula='At fixed shape and constant whole-body angular speed in COM freefall, u_centrifugal=-0.5*dI/dq*Omega²/gear.')
        report['sine_sign']='For delta=phi_l-phi_k, S=sum_b m_b*(a_bl,z*a_bk,x-a_bl,x*a_bk,z); canonical frequency reversal negates S only.'
        report['passed']=bool(report['validation']['FP64_connection_max_abs']<1e-10 and report['validation']['FP64_H_max_abs']<1e-8
                               and report['validation']['FP64_inertia_gradient_max_abs']<1e-10)
        report['status']='exact_weight_compilation_validated' if report['passed'] else 'compiled_weight_parity_failed'
        if (time.perf_counter()-before)*1000>args.budget_ms:report['status']='native_budget_exceeded_no_further_work'
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        if args.artifact.exists():report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
