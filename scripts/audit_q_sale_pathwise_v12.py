"""Frozen v12 actor mechanics: same-objective pathwise/score Monte Carlo audit.

Queue CUDA use through mlq. This never updates the live trainer. Conditional
head sensitivity excludes representation, target, optimization and policy bias.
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
import torch
import torch.nn.functional as F
from torch.distributions import Beta, kl_divergence
from scipy.stats import norm as gaussian
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(array(value))
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, (tuple, list)):
        return [clean(x) for x in value]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def summary(value):
    x = np.asarray(array(value), float).ravel(); x = x[np.isfinite(x)]
    return {"n": len(x), "mean": x.mean(), "rms": np.sqrt(np.mean(x*x)), "min": x.min(), "max": x.max()} if len(x) else {"n": 0}


def load_reference(path):
    spec = importlib.util.spec_from_file_location('sale_pathwise_audit_reference', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load frozen audit source: {path}')
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    try:
        spec.loader.exec_module(api)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return api


def verify_snapshot(checkpoint):
    if checkpoint.get('actor_Q_source') != 'postfit' or not checkpoint.get('actor_q_snapshot_matches_audit'):
        raise ValueError('A matched postfit actor_q_snapshot is required')
    snapshot = checkpoint.get('actor_q_snapshot') or {}
    before = (checkpoint.get('prefit') or {}).get('actor')
    if not checkpoint.get('prefit_matches_audit') or not before:
        raise ValueError('Matched behavior actor/prefit optimizer snapshot is unavailable')
    for name in ('critic', 'fixed_encoder'):
        if not snapshot.get(name):
            raise ValueError(f'Missing postfit {name}')
        for key, value in snapshot[name].items():
            current = checkpoint['agent'].get(f'{name}.{key}')
            if current is None or not torch.equal(value, current):
                raise ValueError(f'Actor-Q snapshot differs from current covariance basis: {name}.{key}')
    if set(snapshot.get('actor', {})) != set(before) or any(not torch.equal(snapshot['actor'][key], before[key]) for key in before):
        raise ValueError('Postfit snapshot actor differs from rollout behavior actor')
    return snapshot


def flat_gradient(value, parameters, retain_graph=False):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(value, parameters, retain_graph=retain_graph)])


def q_routes(agent, observations, actions, route='full'):
    zs = agent.fixed_encoder.zs(observations)
    zsa = agent.fixed_encoder.zsa(zs, actions)
    if route == 'direct':
        zsa = zsa.detach()
    raw = actions.detach() if route == 'sale' else actions
    return agent.critic(observations, raw, zsa, zs)


def actor_tangent(actor, observations, direction):
    value, tangent = observations, torch.zeros_like(observations)
    for name, layer in actor.named_children():
        if isinstance(layer, torch.nn.Linear):
            tangent = F.linear(tangent, layer.weight)+F.linear(value, direction[f'{name}.weight'], direction[f'{name}.bias'])
            value = layer(value)
        elif isinstance(layer, torch.nn.Tanh):
            value = value.tanh(); tangent = (1-value.square())*tangent
        else:
            raise TypeError(f'Unsupported actor layer: {type(layer).__name__}')
    return (torch.sigmoid(value)*tangent).chunk(2, -1)


def policy_saturation(actor, observations):
    h1 = actor[1](actor[0](observations))
    h2 = actor[3](actor[2](h1))
    alpha, beta = (1+F.softplus(actor[4](h2))).chunk(2, -1)
    mean = 2*alpha/(alpha+beta)-1
    return torch.stack(((h1.abs() > .99).float().mean(), (h2.abs() > .99).float().mean(),
                        ((alpha-1) < .01).float().mean(), ((beta-1) < .01).float().mean(),
                        (mean.abs() > .95).float().mean(), (1-h1.square()).mean(), (1-h2.square()).mean()))


def coordinate_pressure(alpha, beta, gradient_alpha, gradient_beta, states):
    factor = alpha*beta/(alpha+beta)
    return states*torch.cat((factor*(gradient_alpha-gradient_beta), alpha*gradient_alpha+beta*gradient_beta), -1)


def adam_geometry(optimizer_state, named_parameters, gradients, clip_limit):
    """Exact standard Adam next-step algebra, with actual preexisting moments."""
    groups = optimizer_state['param_groups']
    if len(groups) != 1:
        raise ValueError('Expected one saved actor Adam parameter group')
    group = groups[0]
    if group.get('amsgrad', False) or group.get('maximize', False) or group.get('weight_decay', 0) or group.get('decoupled_weight_decay', False):
        raise ValueError('Unsupported saved Adam variant; refusing approximate geometry')
    if len(group['params']) != len(named_parameters):
        raise ValueError('Saved Adam parameter ordering/length does not match actor')
    device, dtype = gradients.device, gradients.dtype
    first, second, step = [], [], []
    for key, (_, parameter) in zip(group['params'], named_parameters):
        state = optimizer_state['state'].get(key, {})
        first.append(torch.as_tensor(state.get('exp_avg', torch.zeros_like(parameter)), device=device, dtype=dtype).flatten())
        second.append(torch.as_tensor(state.get('exp_avg_sq', torch.zeros_like(parameter)), device=device, dtype=dtype).flatten())
        t = float(state.get('step', 0))+1
        step.append(torch.full((parameter.numel(),), t, device=device, dtype=dtype))
    m0, v0, time = torch.cat(first), torch.cat(second), torch.cat(step)
    beta1, beta2 = group['betas']; lr, eps = float(group['lr']), float(group['eps'])
    descent = -gradients
    norm = descent.norm(dim=-1, keepdim=True)
    clip = (clip_limit/(norm+1e-6)).clamp(max=1)
    applied = descent*clip
    m = beta1*m0+(1-beta1)*applied
    v = beta2*v0+(1-beta2)*applied.square()
    delta = -lr*(m/(1-beta1**time))/(torch.sqrt(v/(1-beta2**time))+eps)
    opposed = m*applied < 0
    return {'delta': delta, 'clip_multiplier': clip.squeeze(-1), 'raw_gradient_norm': norm.squeeze(-1),
            'applied_gradient_norm': applied.norm(dim=-1),
            'opposed_gradient_energy_fraction': (applied.square()*opposed).sum(-1)/applied.square().sum(-1).clamp_min(1e-30),
            'next_first_moment': m, 'next_second_moment': v}


def gradient_comparison(path, score, rng):
    path, score = np.asarray(path, float), np.asarray(score, float)
    r = len(path); mp, ms = path.mean(0), score.mean(0)
    vp = np.sum(path.var(0, ddof=1)); vs = np.sum(score.var(0, ddof=1))
    draws = rng.integers(0, r, (1000, r))
    counts = np.asarray([np.bincount(draw, minlength=r) for draw in draws], dtype=float)
    def bootstrap_trace(x):
        gram = x@x.T
        return (counts@np.diag(gram)-np.einsum('br,rs,bs->b', counts, gram, counts)/r)/(r-1)
    ratios = bootstrap_trace(score)/np.maximum(bootstrap_trace(path), 1e-300)
    difference = path-score
    denom = np.sqrt(np.sum(difference.var(0, ddof=1))/r)
    return {'replicates': r, 'path_gradient_mean_norm': np.linalg.norm(mp), 'score_gradient_mean_norm': np.linalg.norm(ms),
            'mean_gradient_cosine': mp@ms/max(np.linalg.norm(mp)*np.linalg.norm(ms), 1e-300),
            'path_action_mc_variance_trace': vp, 'score_action_mc_variance_trace': vs,
            'score_over_path_variance_trace_ratio': vs/max(vp, 1e-300),
            'paired_replicate_bootstrap_ratio_95': np.quantile(ratios, [.025, .975]),
            'paired_mean_gradient_difference_norm': np.linalg.norm(mp-ms),
            'paired_mc_difference_trace_sem': denom,
            'difference_norm_over_trace_sem': np.linalg.norm(mp-ms)/max(denom, 1e-300),
            'scope': 'Only action-sampling variance at these fixed states and fixed model. Replicate bootstrap does not measure training-seed or state-population uncertainty; trace-standardization is not a calibrated multivariate test.'}


def episode_interval(values, episodes, rng):
    values = np.asarray(values)
    means = np.asarray([values[episodes == key].mean(0) for key in np.unique(episodes)])
    draws = rng.integers(0, len(means), (2000, len(means)))
    return {'source_episode_clusters': len(means), 'episode_balanced_mean': means.mean(0),
            'episode_bootstrap_95': np.quantile(means[draws].mean(1), [.025, .975])}


def mechanics(agent, args, observations, baseline, direction, api, replicates, seed):
    """All gradients ascend the same E[unrestricted twinmean Q(s,clamp(u))]."""
    parameters = tuple(agent.actor.parameters()); n = len(observations); k = args.pathwise_samples
    policy = graph_compile(agent.policy)
    routes = {route: graph_compile(lambda s, a, route=route: q_routes(agent, s, a, route)) for route in ('full', 'direct', 'sale')}
    tangent = graph_compile(lambda s: actor_tangent(agent.actor, s, direction))
    feature_tangent = graph_compile(lambda s, a, d: api.manual_feature_tangents(agent, s, a, d)[1])
    results = {key: [] for key in ('path_gradient', 'score_gradient', 'score_without_baseline_gradient', 'direct_gradient', 'sale_gradient',
                                  'path_coordinate_pressure', 'score_coordinate_pressure', 'direction_head_sensitivity',
                                  'direction_state_head_sensitivity', 'sample_q', 'native_clamp_fraction', 'route_sum_error')}
    repeated = observations[None].expand(k, -1, -1).reshape(k*n, -1)
    for replicate in range(replicates):
        torch.manual_seed(seed+1009*replicate)
        alpha, beta = policy(observations)
        distribution = Beta(alpha, beta, validate_args=False)
        native = distribution.rsample((k,))
        clamped = native.clamp(1e-6, 1-1e-6)
        physical = (2*clamped-1).reshape(k*n, -1)
        q = routes['full'](repeated, physical).mean(-1).reshape(k, n)
        path = flat_gradient(q.mean(), parameters, retain_graph=True)
        direct = flat_gradient(routes['direct'](repeated, physical).mean(), parameters, retain_graph=True)
        sale = flat_gradient(routes['sale'](repeated, physical).mean(), parameters, retain_graph=True)
        da, db = torch.autograd.grad(q.mean(), (alpha, beta), retain_graph=True)
        path_pressure = coordinate_pressure(alpha, beta, da, db, n)
        logprob = distribution.log_prob(native.detach()).sum(-1)
        score_objective = ((q.detach()-baseline[None])*logprob).mean()
        score = flat_gradient(score_objective, parameters, retain_graph=True)
        da, db = torch.autograd.grad(score_objective, (alpha, beta), retain_graph=True)
        score_pressure = coordinate_pressure(alpha, beta, da, db, n)
        no_baseline = flat_gradient((q.detach()*logprob).mean(), parameters, retain_graph=True)
        d_alpha, d_beta = tangent(observations)
        action_directions = []
        for sample in range(k):
            native_alpha, native_beta = torch.autograd.grad(native[sample].sum(), (alpha, beta), retain_graph=True)
            mask = ((native[sample] >= 1e-6) & (native[sample] <= 1-1e-6)).to(native.dtype)
            action_directions.append(2*mask*(native_alpha*d_alpha+native_beta*d_beta))
        physical_direction = torch.stack(action_directions).reshape(k*n, -1).detach()
        first = feature_tangent(repeated, physical.detach(), physical_direction).detach().double()/2
        state_sensitivity = first.reshape(k, n, -1).mean(0)
        sensitivity = state_sensitivity.mean(0)
        with torch.no_grad():
            for name, value in (('path_gradient', path), ('score_gradient', score), ('score_without_baseline_gradient', no_baseline),
                                ('direct_gradient', direct), ('sale_gradient', sale), ('path_coordinate_pressure', path_pressure),
                                ('score_coordinate_pressure', score_pressure), ('direction_head_sensitivity', sensitivity),
                                ('direction_state_head_sensitivity', state_sensitivity), ('sample_q', q),
                                ('native_clamp_fraction', (native != clamped).float().mean()),
                                ('route_sum_error', (path-direct-sale).norm())):
                results[name].append(value.detach().cpu().numpy())
    return {key: np.stack(value) for key, value in results.items()}


def contracts(cli, api):
    import importlib
    torch.manual_seed(1)
    implementation = importlib.import_module(cli.module)
    args = implementation.Args(hidden_dim=16, zs_dim=16)
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (3,), np.float32))
    agent = implementation.Agent(spaces, args).cuda().requires_grad_(False)
    agent.actor.requires_grad_(True)
    obs = torch.randn(32, 3, device='cuda')
    direction = {name: torch.randn_like(parameter)*.1 for name, parameter in agent.actor.named_parameters()}
    result = mechanics(agent, args, obs, torch.zeros(32, device='cuda'), direction, api, 4, 1)
    assert result['route_sum_error'].max() < 1e-5
    flat = torch.cat([value.flatten() for value in direction.values()]).detach().cpu().numpy()
    weights = array(api.head_parameters(agent)).astype(float).reshape(-1)
    mixed = result['direction_head_sensitivity']@weights
    np.testing.assert_allclose(mixed, result['path_gradient']@flat, atol=3e-6, rtol=3e-4)
    # Analytic Beta moments validate the implicit rsample derivative independently.
    alpha = torch.tensor([2., 3.], device='cuda', dtype=torch.float64, requires_grad=True)
    beta = torch.tensor([4., 5.], device='cuda', dtype=torch.float64, requires_grad=True)
    u = Beta(alpha, beta).rsample((131072,)); value = (u*u).sum(-1)
    path = torch.cat(torch.autograd.grad(value.mean(), (alpha, beta), retain_graph=True))
    score_value = ((value.detach()-value.detach().mean())*Beta(alpha, beta).log_prob(u.detach()).sum(-1)).mean()
    score = torch.cat(torch.autograd.grad(score_value, (alpha, beta), retain_graph=True))
    analytic = (alpha*(alpha+1)/((alpha+beta)*(alpha+beta+1))).sum()
    truth = torch.cat(torch.autograd.grad(analytic, (alpha, beta)))
    torch.testing.assert_close(path, truth, atol=.0015, rtol=.03)
    torch.testing.assert_close(score, truth, atol=.003, rtol=.08)
    parameter = torch.nn.Parameter(torch.tensor([1., -2.], device='cuda'))
    optimizer = torch.optim.Adam([parameter], lr=.03, betas=(.8, .9), eps=1e-5, fused=True)
    optimizer.state[parameter] = {'step': torch.tensor(3., device='cuda'), 'exp_avg': torch.tensor([.7, -.4], device='cuda'),
                                  'exp_avg_sq': torch.tensor([.8, .3], device='cuda')}
    state = copy.deepcopy(optimizer.state_dict()); before = parameter.detach().clone()
    ascent = torch.tensor([[3., 4.]], device='cuda')
    prediction = adam_geometry(state, [('p', parameter)], ascent, .5)
    parameter.grad = -ascent[0].clone(); torch.nn.utils.clip_grad_norm_([parameter], .5)
    optimizer.step()
    torch.testing.assert_close(prediction['delta'][0], parameter.detach()-before, atol=2e-7, rtol=2e-5)
    cp = {'actor_Q_source': 'postfit', 'actor_q_snapshot_matches_audit': True, 'prefit_matches_audit': True,
          'prefit': {'actor': {'x': torch.tensor(1.)}}, 'actor_q_snapshot': {'actor': {'x': torch.tensor(1.)},
          'critic': {'x': torch.tensor(2.)}, 'fixed_encoder': {'x': torch.tensor(3.)}},
          'agent': {'critic.x': torch.tensor(2.), 'fixed_encoder.x': torch.tensor(3.)}}
    verify_snapshot(cp); cp['agent']['critic.x'] = torch.tensor(4.)
    try:
        verify_snapshot(cp)
    except ValueError:
        pass
    else:
        raise AssertionError('Mixed snapshot/current covariance basis accepted')
    return {'passed': 6, 'checks': ['compiled full raw+SALE path gradient additivity', 'pathwise mixed head/action sensitivity vs actor-gradient projection',
                                    'implicit Beta second-moment derivative vs analytic truth', 'same-objective Beta score moment derivative vs analytic truth',
                                    'clipped saved-moment Adam algebra vs actual CUDA Adam', 'snapshot identity and mismatched-current-basis rejection'],
            'model_sha256': digest(implementation.__file__), 'reference_sha256': digest(cli.mechanism_source)}


def plots(directory, arrays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    path, score = arrays['path_gradient'], arrays['score_gradient']
    axes[0, 0].scatter(path.mean(0), score.mean(0), s=6, alpha=.4)
    axes[0, 0].set(xlabel='Mean pathwise ascent gradient', ylabel='Mean same-objective score ascent gradient')
    axes[0, 1].plot(np.linalg.norm(path, axis=1), label='pathwise')
    axes[0, 1].plot(np.linalg.norm(score, axis=1), label='score with independent state baseline'); axes[0, 1].legend()
    axes[0, 1].set(xlabel='Independent action replicate', ylabel='Actor gradient norm')
    d = arrays['path_coordinate_pressure'].shape[-1]//2
    axes[1, 0].scatter(arrays['path_coordinate_pressure'].mean(0)[:, :d].ravel(), arrays['score_coordinate_pressure'].mean(0)[:, :d].ravel(), s=6)
    axes[1, 0].set(xlabel='Pathwise Beta mean-coordinate pressure', ylabel='Score Beta mean-coordinate pressure')
    axes[1, 1].scatter(arrays['path_coordinate_pressure'].mean(0)[:, d:].ravel(), arrays['score_coordinate_pressure'].mean(0)[:, d:].ravel(), s=6)
    axes[1, 1].set(xlabel='Pathwise log-concentration pressure (+ contracts variance)', ylabel='Score log-concentration pressure')
    fig.suptitle('Frozen same-objective actor gradients; action MC and model uncertainty are separate')
    fig.tight_layout(); fig.savefig(directory/'sale_pathwise_gradients.png', dpi=170); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--module', default='cleanrl.ppo_continuous_action_q_sale_pathwise_v12')
    p.add_argument('--mechanism-source', type=Path, required=True)
    p.add_argument('--mechanism-dir', type=Path)
    p.add_argument('--output-dir', type=Path, default=ROOT/'benchmarks/q_sale_v7/sale_pathwise_v12')
    p.add_argument('--states', type=int, default=512)
    p.add_argument('--replicates', type=int, default=128)
    p.add_argument('--baseline-samples', type=int, default=64)
    p.add_argument('--post-replicates', type=int, default=64)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--contracts-only', action='store_true')
    cli = p.parse_args()
    configure_runtime(cudnn_deterministic=True, matmul_precision='highest', allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; queue through mlq')
    torch.manual_seed(cli.seed)
    api = load_reference(cli.mechanism_source)
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    if cli.contracts_only:
        report = contracts(cli, api)
        (cli.output_dir/'sale_pathwise_contracts.json').write_text(json.dumps(clean(report), indent=2, allow_nan=False))
        print(json.dumps(clean(report)), flush=True); return
    if cli.checkpoint is None or cli.mechanism_dir is None:
        p.error('--checkpoint and --mechanism-dir are required for a full audit')
    if min(cli.replicates, cli.post_replicates) < 16 or cli.states < 64 or cli.baseline_samples < 8:
        p.error('Full audit requires substantive action/statistical budgets')
    cp = torch.load(cli.checkpoint, map_location='cpu', weights_only=False)
    snapshot = verify_snapshot(cp)
    module, args, current = api.load_agent(cp, cli.module)
    metadata = json.loads((cli.mechanism_dir/'sale_mechanisms.json').read_text())
    if (metadata['checkpoint_sha256'] != digest(cli.checkpoint) or metadata['module_sha256'] != digest(module.__file__)
            or metadata['audit_sha256'] != digest(cli.mechanism_source)):
        raise ValueError('Conditional-head checkpoint/module/source identity mismatch')
    covariance = np.load(cli.mechanism_dir/'sale_mechanisms.npz')['head_covariance']
    agent = copy.deepcopy(current).requires_grad_(False)
    agent.actor.load_state_dict(snapshot['actor']); agent.actor.requires_grad_(True)
    batch = cp['audit_batch']; obs = api.flatten_rows(api.tensor(batch['observations']))
    positions = torch.linspace(0, len(obs)-1, min(cli.states, len(obs)), device='cuda').long()
    observations = obs[positions]
    episodes = np.asarray(batch['clusters']).reshape(-1)[array(positions)]
    named = list(agent.actor.named_parameters()); params = tuple(p for _, p in named)
    actual = torch.cat([(now.detach()-snapshot['actor'][name].to(now)).flatten() for name, now in current.actor.named_parameters()])
    norm = actual.norm()
    if float(norm) == 0:
        raise ValueError('No saved actor movement: actual-direction audit is undefined')
    unit = actual/norm
    direction = {}; offset = 0
    for name, parameter in named:
        direction[name] = unit[offset:offset+parameter.numel()].view_as(parameter); offset += parameter.numel()
    policy = graph_compile(agent.policy)
    alpha, beta = policy(observations)
    # Baseline is held fixed across replicates, sampled independently of ALL
    # estimator actions. Any fixed state-only baseline preserves score identity.
    torch.manual_seed(cli.seed+700001)
    with torch.no_grad():
        native = Beta(alpha, beta, validate_args=False).sample((cli.baseline_samples,)).clamp(1e-6, 1-1e-6)
        repeated = observations[None].expand(cli.baseline_samples, -1, -1).reshape(-1, observations.shape[-1])
        before_q_samples = graph_compile(agent.q_values)(repeated, (2*native-1).reshape(-1, native.shape[-1])).mean(-1).reshape(cli.baseline_samples, len(observations))
        baseline = before_q_samples.mean(0)
    arrays = mechanics(agent, args, observations, baseline, direction, api, cli.replicates, cli.seed+1000003)
    arrays.update(state_positions=array(positions), source_episode_ids=episodes, actual_actor_delta=array(actual), independent_state_baseline=array(baseline), before_policy_q_samples=array(before_q_samples))
    rng = np.random.default_rng(cli.seed)
    weights = array(api.head_parameters(agent)).astype(float).reshape(-1)
    sensitivity = arrays['direction_head_sensitivity'].mean(0)
    projected = arrays['path_gradient']@array(unit)
    projected_feature = arrays['direction_head_sensitivity']@weights
    state_projection = arrays['direction_state_head_sensitivity'].mean(0)@weights
    head_variance = sensitivity@covariance@sensitivity
    head_se = np.sqrt(max(head_variance, 0))
    d = alpha.shape[-1]
    report = {'checkpoint_sha256': digest(cli.checkpoint), 'module_sha256': digest(module.__file__), 'audit_sha256': digest(__file__),
              'reference_sha256': digest(cli.mechanism_source), 'seed': cli.seed,
              'runtime_precision': {'float32_matmul_precision': torch.get_float32_matmul_precision(), 'allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_deterministic': torch.backends.cudnn.deterministic},
              'coordinate_order': ['logit(Beta mean), all action dimensions', 'log(Beta concentration), all action dimensions'],
              'gradient_replicate_seed_protocol': {'behavior': 'seed+1000003+1009*r', 'post_actor': 'seed+2000003+1009*r'},
              'states': len(observations), 'replicates': cli.replicates,
              'state_occupancy_scope': 'Deterministic spread of positions from checkpoint audit_batch: sampled current training rollout under saved behavior actor and its recorded normalization. These are not independent fresh evaluation states; source-episode bootstrap retains episode grouping.',
              'actor_mode': args.actor_mode, 'pathwise_samples': args.pathwise_samples, 'critic_reward_units': api.critic_reward_units(args),
              'objective': 'Ascent of frozen postfit unrestricted twin-mean E[Q(s,2*clamp(u)-1)], u~Beta; native clamp only, no Q clipping. All estimators use same draws. No PPO ratio clipping, advantage standardization, entropy or KL penalty.',
              'fixed_state_baseline': {'draws': cli.baseline_samples, 'seed': cli.seed+700001, 'values': summary(baseline),
                                       'scope': 'Independent state-only baseline, fixed across gradient replicates; estimator remains unbiased for any such baseline. Baseline integration error is conditional, not part of replicate MC uncertainty.'},
              'gradient_estimators': gradient_comparison(arrays['path_gradient'], arrays['score_gradient'], rng),
              'score_without_baseline': gradient_comparison(arrays['path_gradient'], arrays['score_without_baseline_gradient'], rng),
              'mean_coordinate_estimators': gradient_comparison(arrays['path_coordinate_pressure'][..., :d].reshape(cli.replicates, -1), arrays['score_coordinate_pressure'][..., :d].reshape(cli.replicates, -1), rng),
              'concentration_coordinate_estimators': gradient_comparison(arrays['path_coordinate_pressure'][..., d:].reshape(cli.replicates, -1), arrays['score_coordinate_pressure'][..., d:].reshape(cli.replicates, -1), rng),
              'routes': {'sum_error': summary(arrays['route_sum_error']), 'full_gradient_norm': summary(np.linalg.norm(arrays['path_gradient'], axis=1)),
                         'direct_gradient_norm': summary(np.linalg.norm(arrays['direct_gradient'], axis=1)), 'sale_gradient_norm': summary(np.linalg.norm(arrays['sale_gradient'], axis=1)),
                         'semantics': 'Direct holds sampled-action zsa numerically fixed while differentiating raw action. SALE holds raw action fixed while differentiating zsa. Forward values agree; derivative paths add.'},
              'native_clamp_fraction': summary(arrays['native_clamp_fraction']), 'sample_q': summary(arrays['sample_q']),
              'actual_saved_actor_movement_norm': float(norm),
              'conditional_head_direction_functional': {'direction': 'Unit normalized whole saved actor parameter movement; ascent directional derivative',
                    'mean': projected.mean(), 'action_mc_sem': projected.std(ddof=1)/np.sqrt(cli.replicates),
                    'raw_head_variance': head_variance, 'conditional_head_se': head_se,
                    'gaussian_same_sign_sensitivity': (float(gaussian.cdf(abs(projected.mean())/head_se)) if head_variance > 0 else None),
                    'raw_projected_variance_nonpositive': bool(head_variance <= 0),
                    'mixed_feature_vs_autograd_projection_max_error': np.max(np.abs(projected-projected_feature)),
                    'source_episode_interval': episode_interval(state_projection, episodes, rng),
                    'limitation': 'Sensitivity of expected actor-gradient projection to joint frozen head weights, conditional on finite MC draws and fixed features. Not an actor-parameter posterior, certified calibration or full uncertainty.'},
              'limitations': ['Fresh gradient replicates are not historical optimizer-step reconstruction: actual rsample draws, per-step minibatch sequence and intermediate actor parameters were not saved.',
                             'Actual actor movement is a whole optimizer burst. An initial-state gradient or one cloned Adam step cannot explain its complete trajectory.',
                             'Score comparator estimates the same raw expected-Q objective; actual q control uses PPO clipping and advantage normalization, so same-objective variance findings are not a variance ratio of actual training algorithms.',
                             'Q is model prediction. No independent environment-return calibration is provided by this script; a matched v12 physics bank is needed.',
                             'Head covariance excludes SALE/feature, bootstrap/model, optimization/nonstationarity, and prior misspecification error. Twins are jointly correlated, not an epistemic ensemble.']}
    alpha_after, beta_after = graph_compile(current.policy)(observations)
    before_dist, after_dist = Beta(alpha, beta), Beta(alpha_after, beta_after)
    eta_delta = torch.log(alpha_after/beta_after)-torch.log(alpha/beta)
    rho_delta = torch.log(alpha_after+beta_after)-torch.log(alpha+beta)
    variance_ratio = after_dist.variance/before_dist.variance
    arrays.update(behavior_physical_mean=array(2*before_dist.mean-1), behavior_physical_std=array(2*before_dist.stddev),
                  post_actor_physical_mean=array(2*after_dist.mean-1), post_actor_physical_std=array(2*after_dist.stddev),
                  behavior_concentration=array(alpha+beta), post_actor_concentration=array(alpha_after+beta_after),
                  behavior_alpha=array(alpha), behavior_beta=array(beta), post_actor_alpha=array(alpha_after), post_actor_beta=array(beta_after),
                  eta_delta=array(eta_delta), log_concentration_delta=array(rho_delta), policy_variance_ratio=array(variance_ratio),
                  conditional_head_direction_sensitivity=sensitivity)
    pressure = arrays['path_coordinate_pressure'].mean(0)
    saturation_names = ('hidden1_abs_over_099_fraction', 'hidden2_abs_over_099_fraction',
                        'alpha_within_001_of_floor1_fraction', 'beta_within_001_of_floor1_fraction',
                        'physical_mean_abs_over_095_fraction', 'hidden1_mean_tanh_slope', 'hidden2_mean_tanh_slope')
    report['actor_activation_saturation'] = {
        'behavior': dict(zip(saturation_names, array(graph_compile(lambda x: policy_saturation(agent.actor, x))(observations)))),
        'post_actor': dict(zip(saturation_names, array(graph_compile(lambda x: policy_saturation(current.actor, x))(observations))))}
    report['distribution_change'] = {'behavior_to_post_beta_kl': summary(kl_divergence(before_dist, after_dist).sum(-1)),
        'post_to_behavior_beta_kl': summary(kl_divergence(after_dist, before_dist).sum(-1)),
        'behavior_physical_mean': summary(2*before_dist.mean-1), 'post_actor_physical_mean': summary(2*after_dist.mean-1),
        'behavior_physical_std': summary(2*before_dist.stddev), 'post_actor_physical_std': summary(2*after_dist.stddev),
        'behavior_concentration': summary(alpha+beta), 'post_actor_concentration': summary(alpha_after+beta_after),
        'physical_mean_delta': summary(2*(after_dist.mean-before_dist.mean)),
        'physical_std_delta': summary(2*(after_dist.stddev-before_dist.stddev)),
        'log_concentration_delta': summary(rho_delta), 'variance_ratio': summary(variance_ratio),
        'contraction_fraction': episode_interval((array(variance_ratio) < 1).mean(-1), episodes, rng),
        'positive_concentration_pressure_contraction_fraction': episode_interval((pressure[:, d:] > 0).mean(-1), episodes, rng),
        'mean_pressure': summary(pressure[:, :d]), 'concentration_pressure': summary(pressure[:, d:]),
        'first_order_coordinate_movement_projection': episode_interval((pressure*np.concatenate((array(eta_delta), array(rho_delta)), -1)).sum(-1), episodes, rng),
        'semantics': 'Positive log-concentration pressure contracts variance at fixed mean; actual variance also changes with mean. Coordinate projection uses finite saved output movement and is a local approximation.'}
    # Evaluate the same fixed critic after the saved actor burst. These are
    # different policies, not a second independent on-policy data collection.
    torch.manual_seed(cli.seed+800003)
    with torch.no_grad():
        post_native = Beta(alpha_after, beta_after, validate_args=False).sample((cli.baseline_samples,)).clamp(1e-6, 1-1e-6)
        post_q_samples = graph_compile(current.q_values)(repeated, (2*post_native-1).reshape(-1, post_native.shape[-1])).mean(-1).reshape(cli.baseline_samples, len(observations))
        post_baseline = post_q_samples.mean(0)
    current.actor.requires_grad_(True)
    post_arrays = mechanics(current, args, observations, post_baseline, direction, api, cli.post_replicates, cli.seed+2000003)
    arrays.update({f'post_actor_{key}': value for key, value in post_arrays.items()})
    arrays.update(post_policy_q_samples=array(post_q_samples))
    post_mean = post_arrays['path_gradient'].mean(0)
    initial_mean = arrays['path_gradient'].mean(0)
    finite_q_change = array(post_baseline-baseline)
    mc_se = np.sqrt(array(post_q_samples).var(0, ddof=1)/cli.baseline_samples+array(before_q_samples).var(0, ddof=1)/cli.baseline_samples)
    report['frozen_q_finite_policy_change'] = {
        'change_per_state': summary(finite_q_change), 'source_episode_interval': episode_interval(finite_q_change, episodes, rng),
        'conditional_action_mc_sem_of_state_average': np.sqrt(np.sum(mc_se**2))/len(observations),
        'initial_gradient_dot_actual_whole_burst_delta': float(initial_mean@array(actual)),
        'post_actor_gradient_dot_actual_whole_burst_delta': float(post_mean@array(actual)),
        'finite_q_change_state_average': finite_q_change.mean(),
        'scope': 'Independent before/after action draws under the SAME frozen postfit Q, at SAME sampled rollout states; model-predicted improvement, not observed environment improvement. Initial linearization differs from finite policy change when the burst is large.'}
    report['post_actor_saturation'] = {
        'replicates': cli.post_replicates,
        'gradient_estimators': gradient_comparison(post_arrays['path_gradient'], post_arrays['score_gradient'], rng),
        'initial_mean_gradient_norm': np.linalg.norm(initial_mean), 'post_actor_mean_gradient_norm': np.linalg.norm(post_mean),
        'post_over_initial_gradient_norm': np.linalg.norm(post_mean)/max(np.linalg.norm(initial_mean), 1e-300),
        'initial_vs_post_mean_gradient_cosine': initial_mean@post_mean/max(np.linalg.norm(initial_mean)*np.linalg.norm(post_mean), 1e-300),
        'post_mean_coordinate_pressure': summary(post_arrays['path_coordinate_pressure'].mean(0)[:, :d]),
        'post_concentration_coordinate_pressure': summary(post_arrays['path_coordinate_pressure'].mean(0)[:, d:]),
        'post_raw_route_gradient_norm': summary(np.linalg.norm(post_arrays['direct_gradient'], axis=-1)),
        'post_sale_route_gradient_norm': summary(np.linalg.norm(post_arrays['sale_gradient'], axis=-1)),
        'scope': 'Fresh gradients at checkpoint post-actor parameters, using behavior-policy-trained fixed Q. This diagnoses local saturation/model geometry; it is not calibrated Q for the new policy.'}
    post_state = cp.get('optimizers', {}).get('actor')
    if post_state is not None:
        post_geometry = adam_geometry(post_state, list(current.actor.named_parameters()), torch.as_tensor(post_arrays['path_gradient'], device='cuda'), args.max_grad_norm)
        report['post_actor_saturation']['next_step_counterfactual_adam'] = {
            'clip_multiplier': summary(post_geometry['clip_multiplier']), 'applied_gradient_norm': summary(post_geometry['applied_gradient_norm']),
            'step_norm': summary(post_geometry['delta'].norm(dim=-1)),
            'opposed_gradient_energy_fraction': summary(post_geometry['opposed_gradient_energy_fraction']),
            'scope': 'Checkpoint post-burst Adam moments with fresh post-actor gradients; a hypothetical next step.'}
        arrays['post_actor_path_adam_delta'] = array(post_geometry['delta'])
    state = (cp.get('prefit') or {}).get('optimizers', {}).get('actor')
    if state is not None:
        for kind in ('path_gradient', 'score_gradient'):
            geometry = adam_geometry(state, named, torch.as_tensor(arrays[kind], device='cuda'), args.max_grad_norm)
            for key, value in geometry.items():
                arrays[f'{kind}_adam_{key}'] = array(value)
            delta = geometry['delta'].detach()
            report[f'{kind}_counterfactual_adam'] = {'raw_gradient_norm': summary(geometry['raw_gradient_norm']),
                'applied_gradient_norm': summary(geometry['applied_gradient_norm']), 'clip_multiplier': summary(geometry['clip_multiplier']),
                'opposed_gradient_energy_fraction': summary(geometry['opposed_gradient_energy_fraction']),
                'step_norm': summary(delta.norm(dim=-1)),
                'step_vs_actual_burst_cosine': summary(F.cosine_similarity(delta, actual[None], dim=-1)),
                'scope': 'Saved pre-burst behavior actor and Adam moments, fresh specified same-objective gradients. Counterfactual next steps, not recorded historical updates; score steps do not include PPO clipping/normalization.'}
    else:
        report['counterfactual_adam'] = {'available': False, 'reason': 'Saved pre-burst actor optimizer state unavailable'}
    offset = 0; modules = {}
    for name, parameter in named:
        part = slice(offset, offset+parameter.numel()); offset += parameter.numel()
        modules[name] = {kind: summary(np.linalg.norm(arrays[kind][:, part], axis=-1)) for kind in ('path_gradient', 'score_gradient', 'direct_gradient', 'sale_gradient')}
    report['per_actor_parameter_gradient_norm'] = modules
    plots(cli.output_dir, arrays)
    np.savez_compressed(cli.output_dir/'sale_pathwise_arrays.npz', **arrays)
    (cli.output_dir/'sale_pathwise.json').write_text(json.dumps(clean(report), indent=2, allow_nan=False))
    print(json.dumps({'output': str(cli.output_dir), 'states': len(observations), 'replicates': cli.replicates}), flush=True)


if __name__ == '__main__':
    main()
