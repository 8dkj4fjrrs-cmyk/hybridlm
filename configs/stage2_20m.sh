#!/usr/bin/env bash
# Prints the Stage 2 job list at 20M (experiments E0 to E5 of the design doc), one line per
# single-GPU job, in the order they should run. It launches nothing.
#   bash configs/stage2_20m.sh            # training commands
#   bash configs/stage2_20m.sh evals      # extra evaluation commands for E4 / E5
# Every run uses the 20M pilot's settings (configs/stage1_pilot.sh): same data, tokenizer,
# 1e9 tokens, seq 2048, batch 32, lr 3e-3, seed 0. Each experiment changes one thing
# against its control. A pass needs a second seed (SEED=1) before it counts.
DATA=${DATA:-data/mix16k}
SEED=${SEED:-0}
COMMON="--size 20m --data $DATA --tokens 1e9 --seq-len 2048 --batch-size 32 --eval-every 1000 --ckpt-every 1000 --seed $SEED"
R=runs/s2
LANES="--loader lanes --eval-lane-windows 8"

if [ "${1:-train}" = train ]; then
  # E0: Transformer reference, two learning rates
  echo "python -m hybridlm.train --variant T  $COMMON --lr 1e-3 --out $R/E0_T_lr1e-3_s$SEED"
  echo "python -m hybridlm.train --variant T  $COMMON --lr 3e-3 --out $R/E0_T_lr3e-3_s$SEED"
  # E1, E2: C2 at write budgets 0.5 and 0.25 (no new code)
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 --model-overrides '{\"write_budget\": 0.5}' --out $R/E1_C2_b0.5_s$SEED"
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 --model-overrides '{\"write_budget\": 0.25}' --out $R/E2_C2_b0.25_s$SEED"
  # E3: C3 query routing at rho = 0.5 (control: B1 from the pilot)
  echo "python -m hybridlm.train --variant C3 $COMMON --lr 3e-3 --model-overrides '{\"route_budget\": 0.5}' --out $R/E3_C3_r0.5_s$SEED"
  # E4-c and E4: A0 on document lanes, state zeroed every window vs carried
  echo "python -m hybridlm.train --variant A0 $COMMON --lr 3e-3 $LANES --carry-state false --out $R/E4c_A0_lanes_reset_s$SEED"
  echo "python -m hybridlm.train --variant A0 $COMMON --lr 3e-3 $LANES --carry-state true --out $R/E4_A0_lanes_carry_s$SEED"
  # E5-c and E5: E1's model on lanes with carried state, bank off vs bank on (m = 1024, scope doc)
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 $LANES --carry-state true --model-overrides '{\"write_budget\": 0.5}' --out $R/E5c_C2_b0.5_lanes_s$SEED"
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 $LANES --carry-state true --model-overrides '{\"write_budget\": 0.5, \"bank_size\": 1024, \"bank_scope\": \"doc\"}' --out $R/E5_C2_b0.5_bank1024_s$SEED"
fi

if [ "${1:-}" = evals ]; then
  # hf_job.sh already runs the standard suites on every run. E4 and E5 also need recall
  # scored in 2,048-token windows (cross-window identifiers are the 4096 and 16384 distances)
  # and loss by position within documents, in both evaluation modes.
  EV="python scripts/run_evals.py --data $DATA --suites identifier --window 2048 --lane-windows 8"
  for run in E4c_A0_lanes_reset E4_A0_lanes_carry; do
    echo "$EV --ckpt $R/${run}_s$SEED/final.pt --out $R/${run}_s$SEED/evals_window_carry.json"
    echo "$EV --no-carry --ckpt $R/${run}_s$SEED/final.pt --out $R/${run}_s$SEED/evals_window_reset.json"
  done
  for run in E5c_C2_b0.5_lanes E5_C2_b0.5_bank1024; do
    echo "$EV --ckpt $R/${run}_s$SEED/final.pt --out $R/${run}_s$SEED/evals_window_carry.json"
  done
  # E5 against itself with the bank disabled (same weights)
  echo "$EV --no-bank --ckpt $R/E5_C2_b0.5_bank1024_s$SEED/final.pt --out $R/E5_C2_b0.5_bank1024_s$SEED/evals_window_nobank.json"
fi
