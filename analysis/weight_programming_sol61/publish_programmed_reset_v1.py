"""Publish verified complete programmed-policy reset episodes, never partials."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('--controller', required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    artifact = args.result.with_suffix('.npz')
    if result.get('status') != 'actual1000_decision_reset_completed' or result['final']['decisions'] != 1000:
        raise ValueError('Only a complete actual reset episode may publish episodic_return')
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != result['artifact_sha256']:
        raise ValueError('Episode artifact differs from its recorded digest')
    with np.load(artifact, allow_pickle=False) as saved:
        for name, tag in (('rewards', 'episodic_return'), ('run_rewards', 'episode_run_reward'),
                          ('control_rewards', 'episode_control_reward')):
            if saved[name].shape != (1000,) or not np.isfinite(saved[name]).all():
                raise ValueError('Incomplete or nonfinite episode rewards')
            if not np.isclose(saved[name].sum(), result[tag], rtol=0, atol=1e-8):
                raise ValueError('Reward sum does not match recorded full episode')
        if saved['actions'].shape != (1000, 6) or abs(saved['actions']).max() > 1:
            raise ValueError('Malformed or out-of-bounds action history')

    def stat(value):
        return dict(mean=value, sem=0., median=value, min=value, n=1)

    entry = dict(return_value=result['episodic_return'],
                 run=stat(result['episode_run_reward']), ctrl=stat(result['episode_control_reward']),
                 seconds=result['episode_wall_ms']/1000, returns=[result['episodic_return']],
                 fails=int(result['episodic_return'] < 5000))
    entry['return'] = stat(entry.pop('return_value'))
    report = dict(seed=result['seed'], episodes=1, source=str(args.result),
                  source_result_sha256=hashlib.sha256(args.result.read_bytes()).hexdigest(),
                  protocol='One complete 1000-decision reset; singleton SEM zero by convention, not population uncertainty',
                  source_neural_policy=False,
                  timing_note='seconds is episode execution; preparation and end-to-end timing remain in the source result',
                  arms={args.controller:dict(manifest=dict(actor_scalars=result['architecture']['deployed_scalar_entries']),
                                             modes={'deterministic':entry})})
    output = args.result.with_name(args.result.stem+'_evaluation.json')
    output.write_text(json.dumps(report, indent=2)+'\n')
    from analysis.weight_programming_sol61.events import log_evaluation
    run = log_evaluation(output, report, args.controller, 'deterministic', entry)
    print(json.dumps(dict(report=str(output), run=str(run), episodic_return=result['episodic_return'])))


if __name__ == '__main__':
    main()
