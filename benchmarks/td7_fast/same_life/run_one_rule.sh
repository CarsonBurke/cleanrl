# As run.sh, for td7_one_rule_v3 in td7_practice_stack_v2: the learner is a stub, the rule, its belief and its prices (on CUDA) are real.
# Lives end where the rule's horizon does, so that saved states get lived again.      usage (through mlq): bash run_one_rule.sh COARSE STOP_AT [BELIEF]
R=/home/marvin/Documents/repositories/cleanrl; export PYTHONPATH=$R:$R/benchmarks/td7_fast/same_life PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 COARSE=$1; P=$R/.venv/bin/python
H=$R/benchmarks/td7_fast/same_life; D=/var/tmp/td7_fast/same_life_one_$1_$2; rm -rf $D; mkdir -p $D; cd $D; ln -s $R/benchmarks benchmarks; B=${3:-benchmarks/practice_law/common_belief.py:CommonBelief}
C="--stop_at $2 --total_timesteps $2 --learning_starts 5000 --eval_freq 2000 --sweep_freq 6000 --save_freq 3000"
for k in 0 1 2; do $P $H/old.py $R/cleanrl/td7/one_rule/td7_one_rule_v3.py o$k.pkl --exp_name o$k --seed $((k + 1)) --belief $B $C > o$k.log 2>&1 & done
$P $H/old.py $R/cleanrl/td7/selves/td7_practice_value_v11.py o3.pkl --exp_name o3 --seed 1 --stop_at $2 --total_timesteps $2 --learning_starts 5000 --eval_freq 2000 --sweep_freq 6000 > o3.log 2>&1 &
wait
X='"learning_starts":5000,"eval_freq":2000,"sweep_freq":6000,"save_freq":3000'
STACK=td7_practice_stack_v2 $P $H/new.py n.pkl --exp_name n --stop_at $2 --total_timesteps $2 --env_threads 4 --price_batch 12 --arms "[{\"rule\":\"one_rule_v3\",\"seed\":1,\"belief\":\"$B\",$X},{\"rule\":\"one_rule_v3\",\"seed\":2,\"belief\":\"$B\",$X},{\"rule\":\"one_rule_v3\",\"seed\":3,\"belief\":\"$B\",$X},{\"rule\":\"value_v11\",\"seed\":1,$X}]" > n.log 2>&1
tail -n 3 *.log
$P $H/cmp.py $D
