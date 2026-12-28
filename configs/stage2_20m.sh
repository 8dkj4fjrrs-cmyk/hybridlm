#!/usr/bin/env bash
# Prints the Stage 2 job list at 20M (manifest revision 3, S2: 12 runs), one line per
# single-GPU job, in the order they should run. It launches nothing.
#   bash configs/stage2_20m.sh            # training commands
#   bash configs/stage2_20m.sh evals      # evaluation commands (protocols F and W)
# Every run uses the 20M pilot's settings (configs/stage1_pilot.sh): same data, tokenizer,
# 1e9 tokens, seq 2048, batch 32, lr 3e-3, seed 0, plus document isolation inside each
# window (doc_mask: attention never crosses a document boundary; recurrent layers reset).
# Because the pilot had no boundary handling, B1 and B2 are retrained here as the masked
# controls. Each experiment changes one thing against its control. Second seeds: SEED=1.
# Jobs must run the reviewed commit: COMMIT is printed with every list and the job script
# checks out exactly that hash.
DATA=${DATA:-data/mix16k}
SEED=${SEED:-0}
COMMIT=${COMMIT:?set COMMIT to the reviewed commit hash}
COMMON="--size 20m --data $DATA --tokens 1e9 --seq-len 2048 --batch-size 32 --eval-every 1000 --ckpt-every 1000 --seed $SEED --compile true"
R=runs/s2
LANES="--loader lanes --eval-lane-windows 8"
mo() { echo "--model-overrides '{\"doc_mask\": true${1:+, $1}}'"; }  # every run is masked

echo "# commit $COMMIT"
if [ "${1:-train}" = train ]; then
  # E0: Transformer reference, two learning rates
  echo "python -m hybridlm.train --variant T  $COMMON --lr 1e-3 $(mo) --out $R/E0_T_lr1e-3_s$SEED"
  echo "python -m hybridlm.train --variant T  $COMMON --lr 3e-3 $(mo) --out $R/E0_T_lr3e-3_s$SEED"
  # masked controls: B1 (for E3) and B2 (for E1)
  echo "python -m hybridlm.train --variant B1 $COMMON --lr 3e-3 $(mo) --out $R/B1_masked_s$SEED"
  echo "python -m hybridlm.train --variant B2 $COMMON --lr 3e-3 $(mo) --out $R/B2_masked_s$SEED"
  # E1, E2: C2 at write budgets 0.5 and 0.25
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 $(mo '"write_budget": 0.5') --out $R/E1_C2_b0.5_s$SEED"
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 $(mo '"write_budget": 0.25') --out $R/E2_C2_b0.25_s$SEED"
  # E3: C3 query routing at rho = 0.5
  echo "python -m hybridlm.train --variant C3 $COMMON --lr 3e-3 $(mo '"route_budget": 0.5') --out $R/E3_C3_r0.5_s$SEED"
  # E4-c and E4: A0 on document lanes, state zeroed every window vs carried
  echo "python -m hybridlm.train --variant A0 $COMMON --lr 3e-3 $LANES --carry-state false $(mo) --out $R/E4c_A0_lanes_reset_s$SEED"
  echo "python -m hybridlm.train --variant A0 $COMMON --lr 3e-3 $LANES --carry-state true $(mo) --out $R/E4_A0_lanes_carry_s$SEED"
  # E5-r, E5-c: C2 (budget 0.5) on lanes, state reset vs carried; E5: carried state plus the bank
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 $LANES --carry-state false $(mo '"write_budget": 0.5') --out $R/E5r_C2_b0.5_lanes_reset_s$SEED"
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 $LANES --carry-state true $(mo '"write_budget": 0.5') --out $R/E5c_C2_b0.5_lanes_s$SEED"
  echo "python -m hybridlm.train --variant C2 $COMMON --lr 3e-3 $LANES --carry-state true $(mo '"write_budget": 0.5, "bank_size": 1024, "bank_scope": "doc"') --out $R/E5_C2_b0.5_bank1024_s$SEED"
fi

if [ "${1:-}" = evals ]; then
  # Protocol F (one pass over each prompt, up to 16k): every run. --per-unit saves per-item
  # records and per-document losses for the paired cluster bootstrap (evals/stats.py).
  F="python scripts/run_evals.py --data $DATA --suites loss,recall,identifier,efficiency,routing --per-unit"
  for run in E0_T_lr1e-3 E0_T_lr3e-3 B1_masked B2_masked E1_C2_b0.5 E2_C2_b0.25 E3_C3_r0.5 E4c_A0_lanes_reset \
             E4_A0_lanes_carry E5r_C2_b0.5_lanes_reset E5c_C2_b0.5_lanes E5_C2_b0.5_bank1024; do
    echo "$F --ckpt $R/${run}_s$SEED/final.pt --out $R/${run}_s$SEED/evals_F.json"
  done
  # Protocol W (2,048-token windows; only recurrent state and banks cross a window): recall and
  # loss by document position, carried and reset, for the lane runs and their T floor.
  W="python scripts/run_evals.py --data $DATA --suites identifier,recall --window 2048 --lane-windows 8 --per-unit"
  for run in E4c_A0_lanes_reset E4_A0_lanes_carry E5r_C2_b0.5_lanes_reset E5c_C2_b0.5_lanes E5_C2_b0.5_bank1024 E0_T_lr3e-3 E1_C2_b0.5; do
    echo "$W --ckpt $R/${run}_s$SEED/final.pt --out $R/${run}_s$SEED/evals_W_carry.json"
    echo "$W --no-carry --ckpt $R/${run}_s$SEED/final.pt --out $R/${run}_s$SEED/evals_W_reset.json"
  done
  # E5 with its bank disabled (same weights)
  echo "$W --no-bank --ckpt $R/E5_C2_b0.5_bank1024_s$SEED/final.pt --out $R/E5_C2_b0.5_bank1024_s$SEED/evals_W_nobank.json"
fi
