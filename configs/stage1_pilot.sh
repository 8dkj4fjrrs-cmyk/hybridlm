#!/usr/bin/env bash
# Prints the Stage 1 job list (one line per single-GPU job). Pipe into your launcher,
# or run lines one by one on rented RTX 4090s:  bash configs/stage1_pilot.sh | head -3
# Budget in the proposal: about 25 runs, about $45.
DATA=${DATA:-data/mix16k}
COMMON="--size 20m --data $DATA --tokens 1e9 --seq-len 2048 --batch-size 32 --eval-every 1000 --ckpt-every 1000"

# 1. Backbone choice: Gated DeltaNet vs RWKV-7, pure recurrent, 3 seeds each (6 runs)
for seed in 0 1 2; do
  echo "python -m hybridlm.train --variant A0       $COMMON --lr 3e-3 --seed $seed --out runs/s1/backbone_gdn_s$seed"
  echo "python -m hybridlm.train --variant A0-rwkv7 $COMMON --lr 3e-3 --seed $seed --out runs/s1/backbone_rwkv7_s$seed"
done

# 2. Learning-rate sweep, 3 rates for each of A0, B1, B2, C1, C2 (15 runs)
for v in A0 B1 B2 C1 C2; do
  for lr in 1e-3 3e-3 6e-3; do
    echo "python -m hybridlm.train --variant $v $COMMON --lr $lr --out runs/s1/lr_${v}_$lr"
  done
done

# 3. Small synthetic recall models: MQAR at 4 sizes of the fact set, trained at 512 tokens,
#    tested out to 2048 (cheap; several fit on one GPU at once)
for v in A0 A1 B1 C2; do
  for kv in 16 64; do
    echo "python -m hybridlm.train --variant $v --size tiny --data synthetic:mqar --task-kwargs '{\"num_kv\": $kv}' --seq-len 512 --batch-size 64 --steps 10000 --lr 1e-3 --synth-eval-lens '[1024, 2048]' --eval-every 1000 --out runs/s1/mqar_${v}_kv$kv"
  done
done
