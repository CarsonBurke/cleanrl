"""Publish actual native-control decisions without presenting partial episodes as returns."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[2]


def publish(path):
    report = json.loads(path.read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    destination = ROOT / 'runs' / f'HalfCheetah-v4__weight_programming_sol61_{path.stem}__1'
    receipt = destination / 'published.json'
    if receipt.exists() and json.loads(receipt.read_text())['result_sha256'] == digest:
        return str(destination)
    if receipt.exists():
        raise ValueError(f'Result changed after publication: {path}')
    total = 0.
    with SummaryWriter(str(destination)) as writer:
        writer.add_text('protocol', report['protocol'], 0)
        writer.add_text('lineage/result', f'{path.relative_to(ROOT)} sha256={digest}',0)
        for row in report['trace']:
            step = row['step']+1
            total += row['reward']
            writer.add_scalar('diagnostics/partial_episode_return',total,step)
            writer.add_scalar('diagnostics/native_reward',row['reward'],step)
            writer.add_scalar('diagnostics/com_vx',row['com_vx'],step)
            writer.add_scalar('diagnostics/pitch',row['raw'][1],step)
            writer.add_scalar('diagnostics/forecast_rms',row['forecast_rms'],step)
        for plan in report['plans']:
            step = (plan['index']+1)*report['arguments']['execute']
            writer.add_scalar('timing/plan_ms',plan['solve_ms'],step)
            writer.add_scalar('diagnostics/plan_objective',plan['cost'],step)
            if 'recurrence_rms' in plan:
                writer.add_scalar('diagnostics/recurrence_rms',plan['recurrence_rms'],step)
        if report.get('full_episode',False):
            if len(report['trace']) != 1000:
                raise ValueError('Full episode must contain exactly 1000 native rewards')
            writer.add_scalar('charts/episodic_return',total,1000)
        writer.flush()
    receipt.write_text(json.dumps(dict(result_sha256=digest,result=str(path)),indent=2)+'\n')
    return str(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',nargs='+',type=Path)
    args=parser.parse_args()
    for path in args.reports:
        print(publish(path.resolve()))


if __name__ == '__main__':
    main()
