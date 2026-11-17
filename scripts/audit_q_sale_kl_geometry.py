"""Diagnostic-only KL proposal geometry at a frozen split-coordinate Q checkpoint.

No optimizer/controller is changed. Queue CUDA execution through mlq. Fisher is
local; every virtual proposal is rechecked against exact full-rollout joint KL.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gymnasium as gym
import numpy as np
from scipy.special import betaincinv
import torch
from torch.distributions import Beta
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime

CORE_SHA = 'afc87749d3f075581a65bd4ed84179c47a49818eba82836a424060f18c203543'
PATH_SHA = 'a024c8846781447563394121a8aa5f7ea5e43480badc8897336b018a5e713a63'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(path, expected, name):
    if digest(path) != expected:
        raise ValueError(f'Frozen reference SHA mismatch: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load {path}')
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None); raise
    return module


def array(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(array(value))
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def summary(value):
    x = np.asarray(array(value), float).ravel(); x = x[np.isfinite(x)]
    return {'n': len(x), 'mean': x.mean(), 'rms': np.sqrt(np.mean(x*x)), 'min': x.min(), 'max': x.max()} if len(x) else {'n': 0}


def flat(parameters):
    return torch.cat([p.flatten() for p in parameters])


def split(vector, named):
    result = {}; offset = 0
    for name, parameter in named:
        result[name] = vector[offset:offset+parameter.numel()].view_as(parameter)
        offset += parameter.numel()
    if offset != vector.numel():
        raise ValueError('Actor vector has wrong size')
    return result


def exact_kl_dimensions(old_alpha, old_beta, alpha, beta):
    a, b, x, y = (value.double() for value in (old_alpha, old_beta, alpha, beta))
    old_total, total = a+b, x+y
    per_state = (torch.lgamma(x)+torch.lgamma(y)-torch.lgamma(total)-torch.lgamma(a)-torch.lgamma(b)+torch.lgamma(old_total)
                 +(a-x)*(torch.digamma(a)-torch.digamma(old_total))+(b-y)*(torch.digamma(b)-torch.digamma(old_total)))
    return per_state.clamp_min(0).mean(0)


class BetaFisher:
    """Matrix-free JVP/VJP over the analytic independent-Beta Fisher blocks."""
    def __init__(self, actor, observations, reference):
        self.actor, self.observations = actor, observations
        self.named = list(actor.named_parameters()); self.parameters = tuple(p for _, p in self.named)
        self.dtype = self.parameters[0].dtype
        self.policy = graph_compile(lambda s: (1+torch.nn.functional.softplus(actor(s))).chunk(2, -1))
        self.tangent = graph_compile(lambda s, v: reference.actor_tangent(actor, s, split(v, self.named)))
        with torch.no_grad():
            alpha, beta = self.policy(observations)
            a, b = alpha.double(), beta.double(); total = a+b
            self.cross = -torch.polygamma(1, total)
            self.aa = torch.polygamma(1, a)+self.cross
            self.bb = torch.polygamma(1, b)+self.cross

    def factor_tangents(self, vector):
        da, db = self.tangent(self.observations, vector.to(self.dtype))
        return da.detach().double(), db.detach().double()

    def quadratic_dimensions(self, vector):
        da, db = self.factor_tangents(vector)
        return (self.aa*da.square()+2*self.cross*da*db+self.bb*db.square()).mean(0)

    def matvec(self, vector):
        da, db = self.factor_tangents(vector)
        alpha, beta = self.policy(self.observations)
        ga = ((self.aa*da+self.cross*db)/len(self.observations)).to(alpha.dtype)
        gb = ((self.cross*da+self.bb*db)/len(self.observations)).to(beta.dtype)
        gradient = torch.autograd.grad((alpha, beta), self.parameters, grad_outputs=(ga, gb))
        return flat(gradient).detach().to(vector.dtype)


def cg(operator, rhs, damping, iterations, tolerance):
    x = torch.zeros_like(rhs); residual = rhs.clone(); direction = residual.clone()
    squared = residual@residual; initial = squared.sqrt(); history = [float(initial)]
    status = 'iteration_limit'
    for _ in range(iterations):
        product = operator(direction)+damping*direction
        curvature = direction@product
        if not torch.isfinite(curvature) or curvature <= 0:
            status = 'nonpositive_or_nonfinite_curvature'; break
        step = squared/curvature
        x = x+step*direction; residual = residual-step*product
        next_squared = residual@residual; history.append(float(next_squared.sqrt()))
        if next_squared.sqrt() <= tolerance*initial:
            status = 'converged'; break
        direction = residual+(next_squared/squared)*direction; squared = next_squared
    true_residual = rhs-(operator(x)+damping*x)
    return x, {'status': status, 'iterations': len(history)-1, 'recursive_residual_history': history,
               'true_relative_residual': float(true_residual.norm()/initial.clamp_min(1e-30)),
               'damping': damping, 'tolerance': tolerance}


def expected_gradient(agent, policy_observations, critic_observations, replicates, samples, seed):
    policy = graph_compile(agent.policy); q = graph_compile(agent.q_values)
    parameters = tuple(agent.actor.parameters()); n = len(policy_observations)
    states = critic_observations[None].expand(samples, -1, -1).reshape(samples*n, -1)
    gradients = []
    for index in range(replicates):
        torch.manual_seed(seed+1009*index)
        alpha, beta = policy(policy_observations)
        native = Beta(alpha, beta, validate_args=False).rsample((samples,)).clamp(1e-6, 1-1e-6)
        objective = q(states, (2*native-1).reshape(samples*n, -1)).mean()
        gradient = flat(torch.autograd.grad(objective, parameters)).detach()
        gradients.append(gradient)
    return torch.stack(gradients)


def set_candidate(actor, base, direction, scale):
    parts = split(direction, list(actor.named_parameters()))
    with torch.no_grad():
        for name, parameter in actor.named_parameters():
            parameter.copy_(base[name]+scale*parts[name])


def verify_snapshot(checkpoint):
    if checkpoint.get('actor_Q_source') not in ('postfit', 'postfit_action_return_split_coordinates'):
        raise ValueError('Expected an unrestricted postfit action-Q snapshot')
    if not checkpoint.get('prefit_matches_audit') or not checkpoint.get('actor_q_snapshot_matches_audit'):
        raise ValueError('Matched pre/postfit snapshots unavailable')
    snapshot = checkpoint.get('actor_q_snapshot') or {}
    if not snapshot.get('actor'):
        raise ValueError('Behavior actor unavailable')
    before = checkpoint['prefit']['actor']
    if set(before) != set(snapshot['actor']) or any(not torch.equal(before[k], snapshot['actor'][k]) for k in before):
        raise ValueError('Behavior actor snapshot mismatch')
    for module in ('critic', 'fixed_encoder'):
        if not snapshot.get(module):
            raise ValueError(f'Missing postfit {module}')
        for key, value in snapshot[module].items():
            if not torch.equal(value, checkpoint['agent'][f'{module}.{key}']):
                raise ValueError(f'Current/postfit {module} mismatch')
    return snapshot


def episode_interval(values, episodes, seed):
    groups = np.asarray([values[episodes == key].mean() for key in np.unique(episodes)])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), (2000, len(groups)))
    return {'source_episode_clusters': len(groups), 'episode_balanced_mean': groups.mean(),
            'bootstrap_95': np.quantile(groups[draws].mean(1), [.025, .975])}


def q_integral(agent, alpha, beta, critic_observations, uniforms, q_function):
    native = betaincinv(array(alpha)[None].astype(float), array(beta)[None].astype(float), uniforms)
    if not np.isfinite(native).all():
        raise ValueError('Nonfinite inverse-Beta action sample')
    actions = torch.as_tensor((2*np.clip(native, 1e-6, 1-1e-6)-1).astype(np.float32), device='cuda')
    samples, n, d = actions.shape
    observations = critic_observations[None].expand(samples, -1, -1).reshape(samples*n, -1)
    with torch.no_grad():
        result = torch.cat([q_function(s, a).mean(-1).clone() for s, a in
                            zip(observations.split(4096), actions.reshape(samples*n, d).split(4096))])
    return array(result).reshape(samples, n)


def contracts(cli, core, reference):
    import importlib
    module = importlib.import_module(cli.module)
    args = module.Args(hidden_dim=16, zs_dim=16)
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (3,), np.float32))
    agent = module.Agent(spaces, args).cuda().double().requires_grad_(False); agent.actor.requires_grad_(True)
    observations = torch.randn(24, 3, device='cuda', dtype=torch.float64)
    fisher = BetaFisher(agent.actor, observations, reference)
    n = sum(p.numel() for p in agent.actor.parameters())
    u = torch.randn(n, device='cuda', dtype=torch.float64); u /= u.norm()
    v = torch.randn_like(u); v /= v.norm()
    fu, fv = fisher.matvec(u), fisher.matvec(v)
    torch.testing.assert_close(u@fv, v@fu, atol=1e-12, rtol=1e-9)
    assert float(u@fu) >= 0 and float(v@fv) >= 0
    torch.testing.assert_close(v@fv, fisher.quadratic_dimensions(v).sum(), atol=1e-12, rtol=1e-9)
    before = {name: p.detach().clone() for name, p in agent.actor.named_parameters()}
    with torch.no_grad():
        alpha, beta = (x.detach().clone() for x in agent.policy(observations))
    values = []
    for sign in (-1, 1):
        set_candidate(agent.actor, before, v, sign*.001)
        with torch.no_grad():
            a, b = agent.policy(observations)
            values.append(exact_kl_dimensions(alpha, beta, a, b).sum())
    set_candidate(agent.actor, before, v, 0)
    torch.testing.assert_close(sum(values)/(.001**2), v@fv, atol=1e-8, rtol=.002)
    rhs = torch.randn_like(v)
    solution, report = cg(fisher.matvec, rhs, .1, 80, 1e-8)
    assert report['true_relative_residual'] < 2e-8
    # Split coordinates: Fisher depends only on policy inputs; Q gradients must
    # use critic inputs and preserve policy alpha/beta under their replacement.
    canonical = observations*.3+2
    first = expected_gradient(agent, observations, canonical, 2, 1, 113)
    second = expected_gradient(agent, observations, observations, 2, 1, 113)
    assert not torch.allclose(first, second)
    torch.testing.assert_close(fisher.matvec(v), fv, atol=1e-12, rtol=1e-9)
    return {'passed': 5, 'checks': ['matrix-free Beta Fisher symmetry/PSD', 'joint-action Fisher equals summed per-factor quadratics',
                                   'FP64 Fisher quadratic versus exact joint-KL centered second difference', 'damped CG true residual',
                                   'policy/critic coordinate separation'], 'cg': report,
            'core_reference_sha256': digest(cli.core_reference), 'path_reference_sha256': digest(cli.path_reference),
            'model_sha256': digest(module.__file__)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--module', default='cleanrl.ppo_continuous_action_q_sale_pathwise_kl_v13')
    p.add_argument('--core-reference', type=Path, default=ROOT/'scripts/.q_sale_mechanism_actor_afc87749.py')
    p.add_argument('--path-reference', type=Path, default=ROOT/'scripts/.q_sale_pathwise_a024c884.py')
    p.add_argument('--output-dir', type=Path, default=ROOT/'benchmarks/q_sale_v13/kl_geometry_3M')
    p.add_argument('--states', type=int, default=512)
    p.add_argument('--gradient-replicates', type=int, default=64)
    p.add_argument('--gradient-samples', type=int, default=1)
    p.add_argument('--evaluation-samples', type=int, default=64)
    p.add_argument('--damping', type=float, default=.001)
    p.add_argument('--cg-iterations', type=int, default=80)
    p.add_argument('--cg-tolerance', type=float, default=1e-5)
    p.add_argument('--kl-target', type=float, default=.03)
    p.add_argument('--max-backtracks', type=int, default=12)
    p.add_argument('--boundary-refinements', type=int, default=10)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--contracts-only', action='store_true')
    cli = p.parse_args()
    configure_runtime(cudnn_deterministic=True, matmul_precision='highest', allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; queue through mlq')
    torch.manual_seed(cli.seed)
    core = load_frozen(cli.core_reference, CORE_SHA, 'kl_geometry_core_reference')
    reference = load_frozen(cli.path_reference, PATH_SHA, 'kl_geometry_path_reference')
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    if cli.contracts_only:
        report = contracts(cli, core, reference)
        (cli.output_dir/'sale_kl_geometry_contracts.json').write_text(json.dumps(clean(report), indent=2, allow_nan=False))
        print(json.dumps(clean(report)), flush=True); return
    if cli.checkpoint is None:
        p.error('--checkpoint is required')
    if cli.states < 64 or cli.gradient_replicates < 16 or cli.evaluation_samples < 16 or cli.damping <= 0 or min(cli.gradient_samples, cli.cg_iterations) < 1 or min(cli.max_backtracks, cli.boundary_refinements) < 0 or not 0 < cli.kl_target <= .03:
        p.error('Invalid full audit statistical budget, damping or KL cap')
    cp = torch.load(cli.checkpoint, map_location='cpu', weights_only=False)
    snapshot = verify_snapshot(cp)
    module, args, current = core.load_agent(cp, cli.module)
    agent = copy.deepcopy(current).requires_grad_(False); agent.actor.load_state_dict(snapshot['actor']); agent.actor.requires_grad_(True)
    batch = cp['audit_batch']
    policy_all = core.tensor(batch.get('policy_observations', batch['observations']))
    critic_all = core.tensor(batch['critic_observations'])
    if policy_all.ndim > 2:
        policy_all, critic_all = policy_all.flatten(0, 1), critic_all.flatten(0, 1)
    positions = torch.linspace(0, len(policy_all)-1, min(cli.states, len(policy_all)), device='cuda').long()
    policy_obs, critic_obs = policy_all[positions], critic_all[positions]
    episodes = np.asarray(batch['clusters']).reshape(-1)[array(positions)]
    gradients = expected_gradient(agent, policy_obs, critic_obs, cli.gradient_replicates, cli.gradient_samples, cli.seed+1000003)
    gradient = gradients.double().mean(0)
    fisher = BetaFisher(agent.actor, policy_obs, reference)
    natural, cg_report = cg(fisher.matvec, gradient, cli.damping, cli.cg_iterations, cli.cg_tolerance)
    adam_state = cp['prefit'].get('optimizers', {}).get('actor')
    if adam_state is None:
        raise ValueError('Saved pre-burst actor Adam moments unavailable')
    geometry = reference.adam_geometry(adam_state, list(agent.actor.named_parameters()), gradient.float()[None], args.max_grad_norm)
    actual = torch.cat([(p.detach()-snapshot['actor'][name].to(p)).flatten() for name, p in current.actor.named_parameters()]).double()
    directions = {'expected_q_gradient': gradient, 'saved_moment_adam': geometry['delta'][0].double(),
                  'actual_accepted_burst': actual, 'damped_fisher_cg': natural}
    candidate = copy.deepcopy(agent).requires_grad_(False)
    base = {name: p.detach().clone() for name, p in candidate.actor.named_parameters()}
    candidate_policy = graph_compile(candidate.policy)
    old_alpha, old_beta = (core.tensor(batch[key]).reshape(len(policy_all), -1) for key in ('alpha', 'beta'))
    with torch.no_grad():
        behavior_alpha, behavior_beta = (x.detach().clone() for x in graph_compile(agent.policy)(policy_obs))
    rng = np.random.default_rng(cli.seed+3000007)
    uniforms = rng.random((cli.evaluation_samples, len(policy_obs), agent.action_dim))
    uniforms = np.clip(uniforms, np.finfo(float).eps, 1-np.finfo(float).eps)
    q_function = graph_compile(agent.q_values)
    reference_q = q_integral(agent, behavior_alpha, behavior_beta, critic_obs, uniforms, q_function)
    arrays = {'state_positions': array(positions), 'source_episode_ids': episodes, 'gradient_replicates': array(gradients),
              'evaluation_uniforms': uniforms, 'reference_q_samples': reference_q, 'actual_accepted_delta': array(actual),
              'cg_direction': array(natural)}
    report = {'checkpoint': str(cli.checkpoint.resolve()), 'checkpoint_sha256': digest(cli.checkpoint), 'module_sha256': digest(module.__file__),
              'audit_sha256': digest(__file__), 'seed': cli.seed,
              'runtime_precision': {'float32_matmul_precision': torch.get_float32_matmul_precision(), 'allow_tf32': torch.backends.cuda.matmul.allow_tf32},
              'core_reference_sha256': CORE_SHA, 'path_reference_sha256': PATH_SHA,
              'evaluation': {'samples_per_state': cli.evaluation_samples, 'uniform_seed': cli.seed+3000007,
                             'pairing': 'Same inverse-Beta quantile uniforms across every candidate and reference; independent of gradient draws.'},
              'kl_target': cli.kl_target, 'kl_numerical_margin': 1e-6,
              'states': len(policy_obs), 'full_rollout_kl_states': len(policy_all), 'source_episode_clusters': len(np.unique(episodes)),
              'state_scope': 'Deterministic spread of current training-rollout states, not independent evaluation states. Policy inputs are stored historical coordinates; critic inputs are canonical fitting coordinates.',
              'objective': 'Frozen postfit unrestricted twin-mean expected Q under native Beta clamp; no PPO clipping or advantage standardization.',
              'gradient': {'replicates': cli.gradient_replicates, 'samples_per_state': cli.gradient_samples,
                           'mean_norm': float(gradient.norm()), 'action_mc_sem_trace': float(gradients.double().var(0, unbiased=True).sum().sqrt()/np.sqrt(cli.gradient_replicates))},
              'cg': cg_report, 'damping_note': 'Predeclared numerical diagnostic damping, not a trained algorithm or tuned hyperparameter. Full FVP uses FP32 actor/JVP/VJP with FP64 Fisher blocks and CG accumulation; true residual is reported. FP64 contracts validate algebra, not the full FP32 conditioning.',
              'actual_controller': cp.get('actor_trust_region'), 'directions': {},
              'limitations': ['Actual whole-burst displacement includes many optimizer steps and accepted LR retries. One-step directions are fresh counterfactual proposals, not historical step reconstruction.',
                             'Fisher and gradient are estimated on the selected rollout states; exact KL feasibility is checked on the entire stored rollout and is not a guarantee on unseen-state KL.',
                             'Finite frozen-Q improvement is model prediction, not independent environment return or uncertainty calibration.',
                             'Validation integration uniforms are independent of gradient samples and shared across proposals. Step selection uses KL only, avoiding validation-gain selection; reported MCSE is action integration uncertainty at fixed states.',
                             'Fisher damping and finite-CG residual affect direction. A local quadratic prediction never certifies nonlinear KL feasibility.']}
    full_fisher = BetaFisher(agent.actor, policy_all, reference)
    normalized = {}
    for name, raw in directions.items():
        norm = raw.norm()
        if not torch.isfinite(norm) or norm == 0:
            report['directions'][name] = {'available': False, 'reason': 'Zero/nonfinite direction'}; continue
        direction = (raw/norm).float(); normalized[name] = array(direction)
        product = fisher.matvec(direction.double())
        quadratic = float(direction.double()@product)
        full_quadratic = float(full_fisher.quadratic_dimensions(direction.double()).sum())
        linear = float(gradient@direction.double())
        if not np.isfinite(quadratic) or quadratic <= 0:
            report['directions'][name] = {'available': False, 'reason': 'Nonpositive Fisher quadratic', 'raw_quadratic': quadratic}; continue
        initial_scale = np.sqrt(2*cli.kl_target/quadratic)
        scales = [initial_scale*x for x in (.25, .5, 1., 2.)]
        feasible_scale = None; infeasible_upper = None; backtracks = []
        for attempt in range(cli.max_backtracks+1):
            scale = initial_scale*(.5**attempt)
            set_candidate(candidate.actor, base, direction, scale)
            with torch.no_grad():
                a, b = candidate_policy(policy_all)
                dimensions = exact_kl_dimensions(old_alpha, old_beta, a, b)
                exact = float(dimensions.sum())
            backtracks.append({'scale': scale, 'full_rollout_joint_kl': exact})
            scales.append(scale)
            if np.isfinite(exact) and exact <= cli.kl_target-1e-6:
                feasible_scale = scale; break
            infeasible_upper = scale
        # Refine a feasible/infeasible bracket using KL alone, to compare
        # directions at similar realized budgets rather than arbitrary halves.
        if feasible_scale is not None and infeasible_upper is None:
            for expansion in range(1, 5):
                trial_scale = initial_scale*(2**expansion)
                set_candidate(candidate.actor, base, direction, trial_scale)
                with torch.no_grad():
                    a, b = candidate_policy(policy_all)
                    exact = float(exact_kl_dimensions(old_alpha, old_beta, a, b).sum())
                backtracks.append({'scale': trial_scale, 'full_rollout_joint_kl': exact, 'phase': 'bracket_expansion'})
                if not np.isfinite(exact) or exact > cli.kl_target-1e-6:
                    infeasible_upper = trial_scale; break
                feasible_scale = trial_scale
        if feasible_scale is not None and infeasible_upper is not None:
            for _ in range(cli.boundary_refinements):
                midpoint = (feasible_scale+infeasible_upper)/2
                set_candidate(candidate.actor, base, direction, midpoint)
                with torch.no_grad():
                    a, b = candidate_policy(policy_all)
                    exact = float(exact_kl_dimensions(old_alpha, old_beta, a, b).sum())
                backtracks.append({'scale': midpoint, 'full_rollout_joint_kl': exact, 'phase': 'bracket_refinement'})
                if np.isfinite(exact) and exact <= cli.kl_target-1e-6:
                    feasible_scale = midpoint
                else:
                    infeasible_upper = midpoint
        if feasible_scale is not None:
            scales.append(feasible_scale)
        if name == 'actual_accepted_burst':
            scales.append(float(norm))
        curve = []
        for point, scale in enumerate(sorted(set(scales))):
            set_candidate(candidate.actor, base, direction, scale)
            original_actor_endpoint = name == 'actual_accepted_burst' and scale == float(norm)
            if original_actor_endpoint:
                candidate.actor.load_state_dict(current.actor.state_dict())
            with torch.no_grad():
                a_all, b_all = candidate_policy(policy_all)
                dimensions = exact_kl_dimensions(old_alpha, old_beta, a_all, b_all)
                exact = float(dimensions.sum())
                a, b = a_all[positions], b_all[positions]
            values = q_integral(agent, a, b, critic_obs, uniforms, q_function)
            difference = values-reference_q
            by_state = difference.mean(0); by_action = difference.mean(1)
            action_se = difference.std(0, ddof=1)/np.sqrt(cli.evaluation_samples)
            row = {'scale': scale, 'candidate_source': 'exact_saved_post_actor' if original_actor_endpoint else 'virtual_direction_step', 'linearized_gain': linear*scale, 'fisher_predicted_kl_subset': .5*quadratic*scale**2,
                   'fisher_predicted_kl_full': .5*full_quadratic*scale**2, 'exact_full_rollout_joint_kl': exact,
                   'exact_state_mean_kl_by_action_dimension': array(dimensions), 'feasible': bool(np.isfinite(exact) and exact <= cli.kl_target-1e-6),
                   'measured_frozen_q_gain': difference.mean(), 'paired_action_mc_sem': by_action.std(ddof=1)/np.sqrt(cli.evaluation_samples),
                   'per_state_mc_sem': summary(action_se), 'source_episode_gain': episode_interval(by_state, episodes, cli.seed),
                   'selected_by_kl_backtracking_only': feasible_scale is not None and scale == feasible_scale}
            curve.append(row)
            arrays[f'{name}_curve_{point}_q_difference'] = difference
        projection_replicates = array(gradients.double()@direction.double())
        report['directions'][name] = {'available': True, 'unscaled_direction_norm': float(norm),
            'g_dot_unit_direction': linear, 'g_dot_original_direction': linear*float(norm),
            'fisher_unit_quadratic': quadratic, 'fisher_unit_quadratic_full_rollout': full_quadratic,
            'half_fisher_original_quadratic': .5*quadratic*float(norm)**2,
            'linearized_gain_over_sqrt_fisher_quadratic': linear/np.sqrt(quadratic),
            'gradient_projection_action_mc_sem': projection_replicates.std(ddof=1)/np.sqrt(cli.gradient_replicates),
            'projection_sem_scope': 'Plug-in MC SEM holding this data-derived direction fixed; excludes proposal-direction selection uncertainty.',
            'fisher_prediction_initial_scale': initial_scale, 'kl_only_backtracking': backtracks,
            'selected_feasible_scale': feasible_scale, 'boundary_bracket_found': infeasible_upper is not None,
            'boundary_refinement_scope': 'Diagnostic KL-only virtual parameter scaling; local feasible/infeasible bracket, not a claim of globally monotone KL or a training controller.', 'curve': curve}
        arrays[f'{name}_unit_direction'] = array(direction)
    names = list(normalized)
    matrix = np.asarray([normalized[name] for name in names])
    report['direction_cosines'] = {'names': names, 'cosines': matrix@matrix.T}
    report['saved_moment_adam'] = {k: summary(v) for k, v in geometry.items() if k not in ('delta', 'next_first_moment', 'next_second_moment')}
    report['saved_moment_adam']['recorded_prefit_learning_rate'] = float(adam_state['param_groups'][0]['lr'])
    report['saved_moment_adam']['magnitude_scope'] = 'Unscaled Adam magnitude uses recorded prefit LR, not necessarily accepted-burst retry LR. Unit direction is invariant to this scalar LR.'
    np.savez_compressed(cli.output_dir/'sale_kl_geometry_arrays.npz', **arrays)
    (cli.output_dir/'sale_kl_geometry.json').write_text(json.dumps(clean(report), indent=2, allow_nan=False))
    plot(cli.output_dir, report)
    print(json.dumps({'output': str(cli.output_dir), 'directions': list(report['directions']), 'cg_status': cg_report['status']}), flush=True)


def plot(directory, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, direction in report['directions'].items():
        if not direction.get('available'):
            continue
        curve = direction['curve']
        kl = [x['exact_full_rollout_joint_kl'] for x in curve]
        gain = [x['measured_frozen_q_gain'] for x in curve]
        se = [x['paired_action_mc_sem'] for x in curve]
        axes[0].errorbar(kl, gain, yerr=1.96*np.asarray(se), marker='.', label=name)
        axes[1].plot([x['fisher_predicted_kl_full'] for x in curve], kl, marker='.', label=name)
    axes[0].axvline(report['kl_target'], color='k', ls='--'); axes[0].axhline(0, color='k', lw=.5)
    axes[0].set(xlabel='Exact full-rollout joint forward KL', ylabel='Frozen-Q gain; ±1.96 action MC SEM')
    axes[1].set(xlabel='Local Fisher predicted KL on full rollout', ylabel='Exact full-rollout joint forward KL')
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(directory/'sale_kl_geometry.png', dpi=170); plt.close(fig)


if __name__ == '__main__':
    main()
