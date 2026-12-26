# Both trainers' real main loops with a stub for the learner (stub.py): every row, allocation, count, log line and model compared (cmp.py).
# usage (through mlq): bash run.sh COARSE STOP_AT      COARSE multiplies the physics step; at 7 bodies break often
R=/home/marvin/Documents/repositories/cleanrl; export PYTHONPATH=$R:$R/benchmarks/td7_fast/same_life PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 COARSE=$1; P=$R/.venv/bin/python; S=$R/cleanrl/td7/selves
H=$R/benchmarks/td7_fast/same_life; D=/var/tmp/td7_fast/same_life_$1_$2; rm -rf $D; mkdir -p $D; cd $D
C="--stop_at $2 --total_timesteps 60000 --learning_starts 5000 --eval_freq 2000 --sweep_freq 6000"
$P $H/old.py $S/td7_practice_control_v2.py o0.pkl --exp_name o0 --seed 1 $C > o0.log 2>&1 &
$P $H/old.py $S/td7_practice_value_v11.py o1.pkl --exp_name o1 --seed 2 $C --select_from 9000 --select_freq 3000 --select_eps 4 > o1.log 2>&1 &
$P $H/old.py $S/td7_practice_value_v11.py o2.pkl --exp_name o2 --seed 3 --no-plan $C --select_from 9000 --select_freq 3000 --select_eps 4 > o2.log 2>&1 &
$P $H/old.py $S/td7_practice_value_v11_fine.py o3.pkl --exp_name o3 --seed 1 $C --select_from 9000 --select_freq 3000 --select_eps 4 > o3.log 2>&1 &
wait
X='"learning_starts":5000,"eval_freq":2000,"sweep_freq":6000,"save_freq":3000,"select_freq":3000,"select_eps":4'
STACK=${STACK:-td7_practice_stack_v1} $P $H/new.py n.pkl --exp_name n --stop_at $2 --total_timesteps 60000 --env_threads 4 --arms "[{\"rule\":\"control_v2\",\"seed\":1,$X},{\"rule\":\"value_v11\",\"seed\":2,\"select_from\":9000,$X},{\"rule\":\"value_v11\",\"seed\":3,\"plan\":false,\"select_from\":9000,$X},{\"rule\":\"value_v11\",\"seed\":1,\"physics_divide\":8,\"select_from\":9000,$X}]" > n.log 2>&1
tail -n 3 *.log
$P $H/cmp.py $D
