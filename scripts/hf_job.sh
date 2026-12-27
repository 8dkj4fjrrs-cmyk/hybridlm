#!/usr/bin/env bash
# Runs one or more training commands inside a Hugging Face Job, with a storage bucket
# mounted at $OUT_ROOT (default /out). Data is read from $OUT_ROOT/data/<name> and
# copied to local disk; run directories are synced back every $SYNC_EVERY seconds,
# so a job that is stopped can be resubmitted and resumes from its last checkpoint.
#
#   bash scripts/hf_job.sh "python -m hybridlm.train --variant C2 ... --out runs/s1/x" ["cmd2" ...]
#
# Commands run in parallel on the one GPU. Each gets --compile $COMPILE (default true)
# and falls back to eager mode if compilation fails before the first checkpoint.
# Language-model runs are then scored with scripts/run_evals.py. Commands are copied
# from configs/stage1_pilot.sh, so they use $DATA for the data directory.
set -uo pipefail
OUT_ROOT=${OUT_ROOT:-/out}
DATA_NAME=${DATA_NAME:-mix16k}
COMPILE=${COMPILE:-true}
SYNC_EVERY=${SYNC_EVERY:-600}
EVAL_SUITES=${EVAL_SUITES:-loss,recall,identifier,efficiency}
WORK=/tmp/work
REPO=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$WORK/runs"
cd "$WORK"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if printf '%s\n' "$@" | grep -q -- '\$DATA'; then
  mkdir -p data
  cp -r "$OUT_ROOT/data/$DATA_NAME" "data/$DATA_NAME" || { echo "no data at $OUT_ROOT/data/$DATA_NAME"; exit 1; }
  export DATA="$WORK/data/$DATA_NAME"
  echo "data copied: $(du -sh "$DATA" | cut -f1)"
fi

out_of() { sed -E 's/.*--out ([^ ]+).*/\1/' <<<"$1"; }

sync_run() {  # local run dir -> bucket (skip the temp checkpoint being written)
  local d=$1
  mkdir -p "$OUT_ROOT/$d"
  for f in "$d"/*; do
    [ -e "$f" ] || continue
    case "$f" in *.tmp) continue ;; esac
    cp -f "$f" "$OUT_ROOT/$d/" 2>/dev/null || true
  done
}

run_one() {
  local cmd=$1 out
  out=$(out_of "$cmd")
  mkdir -p "$out"
  if [ -d "$OUT_ROOT/$out" ]; then
    if [ -f "$OUT_ROOT/$out/DONE" ]; then echo "[$out] already done"; return 0; fi
    cp -f "$OUT_ROOT/$out"/* "$out/" 2>/dev/null && echo "[$out] restored from bucket"
  fi
  ( while sleep "$SYNC_EVERY"; do sync_run "$out"; done ) &
  local syncer=$!
  local t0=$SECONDS
  eval "$cmd --compile $COMPILE" > "$out/train.txt" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] && [ "$COMPILE" = true ] && [ ! -f "$out/ckpt.pt" ]; then
    echo "[$out] compiled run failed (rc=$rc), retrying in eager mode"
    tail -5 "$out/train.txt"
    mv "$out/train.txt" "$out/train_compile_failed.txt"
    rm -f "$out/log.jsonl"
    eval "$cmd --compile false" > "$out/train.txt" 2>&1
    rc=$?
  fi
  echo "[$out] train rc=$rc after $(( (SECONDS - t0) / 60 )) min; $(grep -E '^step ' "$out/train.txt" | tail -1)"
  if [ $rc -eq 0 ] && [[ "$cmd" != *synthetic:* ]]; then
    python "$REPO/scripts/run_evals.py" --ckpt "$out/final.pt" --data "$DATA" --suites "$EVAL_SUITES" \
      --contexts 4096,16384 --out "$out/evals.json" > "$out/evals.txt" 2>&1
    echo "[$out] evals rc=$? after $(( (SECONDS - t0) / 60 )) min"
  fi
  kill $syncer 2>/dev/null
  [ $rc -eq 0 ] && date -u +%FT%TZ > "$out/DONE"
  sync_run "$out"
  return $rc
}

pids=()
for cmd in "$@"; do
  run_one "$cmd" &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "ALL_DONE status=$status"
exit $status
