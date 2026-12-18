#!/bin/bash
# S4 then S1 (Report 4). Run from phase2/autopass_sim.
set -e
PY="env -u PYTHONPATH PYTHONUNBUFFERED=1 $HOME/venvs/apsim/bin/python"
PHI=$(python3 -c "import json;print(round(json.load(open('results/report4/p1.json'))['phi'],4))")
$PY tools/report4/s4_measured.py --p1 results/report4/p1.json --procs 18 --out results/report4/s4 > results/report4/logs/s4.log 2>&1
for mode in fixed bonferroni mixture; do for phi in $PHI 0.0 0.3 0.6; do
  $PY tools/s1_false_pass.py --trials 20000 --looks 1 5 20 80 --K 20 --modes $mode --phi $phi --out results/report4/s1/${mode}_${phi} > results/report4/logs/s1_${mode}_${phi}.log 2>&1 &
done; done
wait
echo done > results/report4/logs/bg_done
