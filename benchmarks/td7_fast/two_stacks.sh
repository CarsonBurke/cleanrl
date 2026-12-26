# Several stacked learners at once under a private MPS server. usage (through mlq, alone): bash benchmarks/td7_fast/two_stacks.sh "8 8" "10 10" ...
export CUDA_MPS_PIPE_DIRECTORY=/var/tmp/td7_fast/mps_pipe CUDA_MPS_LOG_DIRECTORY=/var/tmp/td7_fast/mps_log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control' EXIT
for arms in "$@"; do
  echo "## stacks of $arms"
  pids=
  for k in $arms; do .venv/bin/python -u benchmarks/td7_fast/measure_stack.py --seconds 25 --arms $k | grep '"K"' & pids="$pids $!"; done
  wait $pids
done
