# Eight old control runs beside a stack of eight, all at seed 1, each with its own stream of batches, to 200k steps, under a private MPS server.
set -o pipefail
export CUDA_MPS_PIPE_DIRECTORY=/var/tmp/td7_fast/mps_pipe CUDA_MPS_LOG_DIRECTORY=/var/tmp/td7_fast/mps_log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control' EXIT
.venv/bin/python -u benchmarks/td7_fast/streams/new.py 101 --exp-name td7_streams_stack --arms benchmarks/td7_fast/streams/arms.json --env-threads 4 --stop-at 200000 --seed 1 2>&1 | tail -5 & pids=$!
for s in 101 102 103 104 105 106 107 108; do
  .venv/bin/python -u benchmarks/td7_fast/streams/old.py $s --exp-name td7_streams_old_$s --stop-at 200000 --seed 1 2>&1 | tail -3 & pids="$pids $!"
done
status=0; for p in $pids; do wait $p || status=1; done; exit $status
