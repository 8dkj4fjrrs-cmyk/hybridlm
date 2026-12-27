#!/usr/bin/env bash
# Stage 2a, Phase 1: A0, B1 and B2 at 125M, one seed each.
# Like configs/stage1_pilot.sh, this only PRINTS commands, one per line. It starts nothing.
#
#   bash configs/stage2a_125m.sh          # the 3 training runs
#   bash configs/stage2a_125m.sh bench    # 3 timing runs of 60 steps each (run these first)
#   bash configs/stage2a_125m.sh evals    # the scoring command for each finished run
#
# Choices (override with environment variables):
#   DATA    the pilot's data (1B text + 1B code tokens, 16k-token vocabulary). The model
#           takes its vocabulary size from the data, so these are ~121M-parameter models
#           (the 125m preset's 133M assumes a 32k vocabulary). Reusing it keeps the val
#           set and recall/identifier eval sets identical to the 20M pilot.
#   TOKENS  2.5B per run: 20 tokens per parameter. The proposal planned 5B, which does
#           not fit the remaining budget. Windows are sampled at random, so 2.5B tokens
#           from a 2B-token set means each token is seen about 1.25 times on average.
#   LR      1.5e-3. 3e-3 was best at 20M; larger models usually want a lower rate, and
#           there is no budget for a sweep at 125M. This is a judgment call, not measured.
#   Batch   16 sequences x 2048 tokens x 4 accumulation steps = 131k tokens per optimizer
#           step (the pilot used 65k), about 19,000 steps per run.
#   Seed 0 for all three, so they see the same data in the same order.
#   Checkpoints every 250 steps (about 10 minutes), so an interrupted machine loses little;
#   rerunning the same command resumes from the last checkpoint.
set -euo pipefail
DATA=${DATA:-data/mix16k}
TOKENS=${TOKENS:-2.5e9}
LR=${LR:-1.5e-3}
COMMON="--size 125m --data $DATA --seq-len 2048 --batch-size 16 --grad-accum 4 --lr $LR --warmup-steps 500 --seed 0"

case "${1:-train}" in
  train)
    for v in A0 B1 B2; do
      echo "python -m hybridlm.train --variant $v $COMMON --tokens $TOKENS --eval-every 1000 --ckpt-every 250 --out runs/s2/${v}_125m"
    done ;;
  bench)
    # Same settings, stopped after 60 steps: gives tokens/s (hence hours and cost) and
    # shows whether 16 x 2048 fits in the GPU's memory, for about 15 minutes of GPU time.
    for v in A0 B1 B2; do
      echo "python -m hybridlm.train --variant $v $COMMON --tokens $TOKENS --stop-after 60 --log-every 10 --eval-every 100000 --ckpt-every 100000 --out runs/s2/bench_${v}"
    done ;;
  evals)
    # scripts/hf_job.sh runs this itself after training; on a rented machine run it by hand.
    for v in A0 B1 B2; do
      echo "python scripts/run_evals.py --ckpt runs/s2/${v}_125m/final.pt --data $DATA --suites loss,recall,identifier,efficiency --contexts 4096,16384 --out runs/s2/${v}_125m/evals.json"
    done ;;
  *) echo "usage: $0 [train|bench|evals]" >&2; exit 1 ;;
esac
