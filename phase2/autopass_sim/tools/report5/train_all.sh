#!/bin/bash
# Retrain v2-A (same network, hyperparameters and budgets as Report 3) under the measured noise.
# Three runs at a time, 250k steps each (v2 used 500k; reward gains were small and uneven over the last 100k here). From phase2/autopass_sim:  bash tools/report5/train_all.sh
export OMP_NUM_THREADS=1
one() { python -m autopass_rl.ppo_lag --total-steps "${STEPS:-250000}" --envs 18 --seed "$2" --lam-lr 0.5 --shield \
  --shield-mode mask --budget-dist --robot "$(python tools/report5/rl_configs.py "$1")" \
  --out "results_rl/r5/$1_s$2" > "/tmp/train_$1_s$2.txt" 2>&1; }
export -f one
printf '%s\n' "robot 0" "privileged 0" "robot 1" "privileged 1" "robot 2" "privileged 2" | xargs -P "${JOBS:-3}" -L 1 bash -c 'one $0 $1'
