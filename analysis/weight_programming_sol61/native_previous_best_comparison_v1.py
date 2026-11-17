"""Matched full-reset comparison with the frozen 9,906 endpoint artifact."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import evaluate
from analysis.weight_programming_sol61.orbit_landing_gate_v1 import load_landing
from analysis.weight_space import core


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();core.configure();torch.set_num_threads(1)
    candidate=json.loads(args.candidate.read_text())
    root=Path('benchmarks/weight_programming_sol61')
    artifact=root/'weights/orbit_ladder_landing_endpoint_v1.pt'
    policy,metadata=load_landing(artifact,episodes=candidate['episodes'],track_metrics=True)
    before=time.perf_counter();result=evaluate(policy.actor,policy,candidate['episodes'],candidate['seed'])
    entry={k:core.summarize(v) for k,v in result.items() if k in ('return','run','ctrl')}
    entry.update(seconds=time.perf_counter()-before,returns=result['return'].tolist(),fails=int((result['return']<5000).sum()))
    previous=json.loads((root/'orbit_ladder_endpoint_v1.json').read_text())
    name='previous_best_ladder_landing_v1'
    report=dict(seed=candidate['seed'],episodes=candidate['episodes'],code_sha256=core.sha256(__file__),
                candidate_sha256=core.sha256(args.candidate),artifact_sha256=core.sha256(artifact),
                protocol='Matched exploratory full1000reset returns; frozen previous best uses embedded normalization.',
                arms={name:{'manifest':previous['arms']['recenter']['manifest'],'modes':{'mean':entry}}},paired={})
    for actor,arm in candidate['arms'].items():
        for mode,record in arm['modes'].items():
            report['paired'][actor+'/'+mode]=core.paired(record['returns'],result['return'])
    core.write_json(args.output,report);log_evaluation(args.output,report,name,'mean',entry)
    print('previous_best',entry['return'],'paired_candidate_minus_previous',report['paired'],flush=True)

if __name__=='__main__':main()
