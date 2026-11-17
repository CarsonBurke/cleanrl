"""Quantized native control with a scaled bounded motor QP.

Diagonal variable scaling makes the BVLS problem insensitive to motor-curvature
units. Relative projected KKT error checks backward accuracy; failed numerical
solves use the planner's existing trust-region retry. Native forward descent
still decides whether any proposed control change is accepted.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import lsq_linear
from analysis.weight_programming_sol61.native_settled_transition_v1 import QuantizedPlanner


class StableQuantizedPlanner(QuantizedPlanner):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.qp_count=0;self.qp_max_raw_residual=0.;self.qp_max_relative_residual=0.
        self.qp_numerical_rejections=0

    def box_step(self,hessian,gradient,lower,upper):
        hessian=.5*(hessian+hessian.T)
        diagonal=np.diag(hessian)
        if not np.all(np.isfinite(diagonal)) or np.any(diagonal<=0):
            self.qp_numerical_rejections+=1
            raise np.linalg.LinAlgError('Nonpositive motor QP curvature')
        inverse_scale=1/np.sqrt(diagonal)
        scaled=hessian*inverse_scale[:,None]*inverse_scale[None,:]
        scaled_gradient=gradient*inverse_scale
        scaled_lower,scaled_upper=lower/inverse_scale,upper/inverse_scale
        factor=np.linalg.cholesky(scaled)
        target=-np.linalg.solve(factor,scaled_gradient)
        solution=lsq_linear(factor.T,target,bounds=(scaled_lower,scaled_upper),
                            method='bvls',tol=1e-12,max_iter=100)
        point=solution.x
        residual=scaled@point+scaled_gradient
        projected=point-np.clip(point-residual,scaled_lower,scaled_upper)
        relative=float(abs(projected).max()/max(1.,abs(point).max()+abs(scaled_gradient).max()))
        value=np.clip(inverse_scale*point,lower,upper)
        raw=value-np.clip(value-(hessian@value+gradient),lower,upper)
        self.qp_count+=1
        self.qp_max_raw_residual=max(self.qp_max_raw_residual,float(abs(raw).max()))
        self.qp_max_relative_residual=max(self.qp_max_relative_residual,relative)
        if not np.isfinite(relative) or relative>1e-10:
            self.qp_numerical_rejections+=1
            raise np.linalg.LinAlgError(f'Scaled motor QP relative residual {relative}')
        return value,solution.active_mask==0
