#!/usr/bin/env bash
# S0: GPU check for the stage-2 20M ladder (manifest revision 3). One L40S, everything in
# sequence, nothing trained to completion. It must report back before any S2 run starts.
#
#   Stage 0  checks: GPU is an L40S, disk, data present, COMMIT given
#   Stage 1  setup: clone the repo at exactly $COMMIT, pip install with torch pinned
#   Stage 2  tests: the whole test suite on the GPU, CUDA tests included; any failure or any
#            skipped test stops the job (on CUDA nothing may be skipped)
#   Stage 3  data: copy the pilot data to local disk, per-file check
#   Stage 4  boundaries: how much cross-document context random and lane windows hold, and
#            validation tokens beyond 2k / 8k into a document (CPU)
#   Stage 5  timing: 30 optimizer steps of each of the 8 S2 layouts with the exact S2 flags
#            (only --stop-after differs), masked first, then the same 8 unmasked: 16 runs,
#            each in its own process. Masking cost = masked vs unmasked of one layout;
#            architecture cost = unmasked layouts against each other
#   Stage 6  decode: C2 on lanes vs C2 with the bank (masked, from stage 5's 30-step
#            checkpoints): latency at 4k and 16k (5 repeats, 256 tokens after 32), KV bytes,
#            inference bank bytes, commit buffer, peak incremental memory; saved bank file size
#   Stage 7  C3: executed attention pairs, FLOPs and wall time against full attention, flex
#            and blocked backends, at 2k and 16k
#   Stage 8  summary: one JSON and one text table: masking and architecture cost, the projected
#            cost of each S2 run, and PM-2 inference memory (KV, recurrent state, bank, commit
#            buffer, peak incremental memory of C2 with the bank over C2 without it)
#
# Stages 0-3 stop the job on any failure. From stage 4 a failed or timed-out item is recorded
# and the next one runs; the job then exits non-zero. Results go to $OUT as they are made.
set -Eeuo pipefail
shopt -s inherit_errexit

COMMIT=${COMMIT:?COMMIT must be the reviewed commit hash}
REPO_URL=${REPO_URL:-https://github.com/8dkj4fjrrs-cmyk/hybridlm}
REPO=${REPO:-/tmp/hybridlm}
DATA_SRC=${DATA_SRC:-/out/data/mix16k}
OUT=${OUT:-/out/runs/s2/s0/$(date -u +%Y%m%dT%H%M%SZ)}
export WORK=${WORK:-/tmp/s0}
STEPS=${STEPS:-30}                 # optimizer steps per timing run
WARM=${WARM:-10}                   # steps left out of steady state
RUN_TIMEOUT=${RUN_TIMEOUT:-300}    # seconds per timing run
# Script-time budget: the 60 min job timeout also covers image pull and mounts, so the script
# keeps 10 min in reserve and skips an item that could not finish inside it.
SCRIPT_BUDGET=${SCRIPT_BUDGET:-3000}

# Run-once guard: HF Jobs runs a job once (no retries unless `attempts` > 1). If this script
# is ever started a second time it exits within seconds. S0_FORCE=1 runs it again on purpose.
MARKER=${MARKER:-/out/runs/s2/s0/.s0_started}
if [ -e "$MARKER" ] && [ "${S0_FORCE:-0}" != 1 ]; then
  echo "S0 already started once ($(cat "$MARKER")); exiting without running"; exit 0
fi
mkdir -p "$(dirname "$MARKER")"; echo "$(date -u +%FT%TZ) $COMMIT" > "$MARKER"
mkdir -p "$WORK" "$OUT"
STAGES="$OUT/stages.tsv"
printf 'stage\tstatus\tseconds\telapsed_s\n' > "$STAGES"
SMI_PID=""
STAGE=init
STAGE_T0=$SECONDS

cleanup() { if [ -n "$SMI_PID" ]; then kill "$SMI_PID" 2>/dev/null || true; fi; }
on_err() {
  local rc=$? line=$1
  printf '%s\tFAILED(rc=%s,line=%s)\t%s\t%s\n' "$STAGE" "$rc" "$line" $((SECONDS - STAGE_T0)) "$SECONDS" >> "$STAGES"
  echo "FATAL: stage '$STAGE' failed at line $line with exit $rc" | tee -a "$OUT/summary.txt" >&2
  cleanup
  exit "$rc"
}
trap 'on_err $LINENO' ERR
trap cleanup EXIT

begin() { STAGE=$1; STAGE_T0=$SECONDS; echo "=== [$(date -u +%T)] $STAGE"; }
end()   { printf '%s\tok\t%s\t%s\n' "$STAGE" $((SECONDS - STAGE_T0)) "$SECONDS" >> "$STAGES"; }

# ---------------------------------------------------------------- stage 0: checks
begin checks
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
grep -q "L40S" "$OUT/gpu.txt" || { echo "expected an L40S"; false; }
avail_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
[ "$avail_gb" -ge 30 ] || { echo "only ${avail_gb} GB free on /tmp"; false; }
[ -f "$DATA_SRC/meta.json" ] || { echo "no data at $DATA_SRC"; false; }
end

# ---------------------------------------------------------------- stage 1: setup
begin setup
if ! command -v git >/dev/null; then
  timeout 300 apt-get update -qq
  timeout 300 apt-get install -y -qq git >/dev/null
fi
rm -rf "$REPO"
timeout 300 git clone -q "$REPO_URL" "$REPO"
git -C "$REPO" fetch -q origin "$COMMIT" 2>/dev/null || true
git -C "$REPO" checkout -q "$COMMIT"
[ "$(git -C "$REPO" rev-parse HEAD)" = "$(git -C "$REPO" rev-parse "$COMMIT^{commit}")" ] || { echo "wrong commit"; false; }
echo "repo $(git -C "$REPO" log --oneline -1) ($(git -C "$REPO" rev-parse HEAD))" | tee "$OUT/summary.txt"
python - > "$WORK/constraints.txt" <<'EOF'
import importlib.metadata as md
for p in ("torch", "triton"):
    print(f"{p}=={md.version(p)}")
print("flash-linear-attention==0.6.2")
print("fla-core==0.6.2")
EOF
cat "$WORK/constraints.txt"
# tokenizers: the decode prompts join documents with the tokenizer's blank-line tokens
timeout 600 pip install -q --no-input -c "$WORK/constraints.txt" -e "$REPO[gpu,dev]" "tokenizers>=0.21,<1.0" \
  > "$OUT/pip.txt" 2>&1
end

# ---------------------------------------------------------------- stage 2: tests
begin tests
cd "$REPO"
python - <<'EOF' | tee -a "$OUT/summary.txt"
import importlib.metadata as md, os, torch, fla
assert torch.cuda.is_available(), "CUDA not available"
want = dict(l.strip().split("==") for l in open(os.environ["WORK"] + "/constraints.txt") if "==" in l)
for p in ("torch", "triton", "flash-linear-attention"):
    assert md.version(p) == want[p], f"{p} is {md.version(p)}, expected {want[p]}"
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", md.version("triton"),
      "fla", md.version("flash-linear-attention"), "gpu", torch.cuda.get_device_name(0))
EOF
timeout 1200 python -m pytest -q -rs -p no:cacheprovider tests 2>&1 | tee "$OUT/pytest.txt"
# the last line must report passes only (warnings allowed): no failed, error or skipped test
last=$(tail -1 "$OUT/pytest.txt")
echo "$last" | grep -qE "^[0-9]+ passed(, [0-9]+ warnings?)? in " \
  || { echo "test suite not clean on CUDA: $last (see pytest.txt)"; false; }
end

# ---------------------------------------------------------------- stage 3: data
begin data
rm -rf "$WORK/mix16k"
timeout 600 cp -r "$DATA_SRC" "$WORK/mix16k"
list_files() { (cd "$1" && find . -type f -printf '%P\t%s\n' | LC_ALL=C sort); }
list_files "$DATA_SRC" > "$OUT/data_src.tsv"
list_files "$WORK/mix16k" > "$OUT/data_dst.tsv"
[ -s "$OUT/data_src.tsv" ] || { echo "no files found in $DATA_SRC"; false; }
cut -f1 "$OUT/data_src.tsv" > "$WORK/src_paths.txt"
cut -f1 "$OUT/data_dst.tsv" > "$WORK/dst_paths.txt"
LC_ALL=C comm -23 "$WORK/src_paths.txt" "$WORK/dst_paths.txt" > "$OUT/data_missing.txt"
LC_ALL=C comm -13 "$WORK/src_paths.txt" "$WORK/dst_paths.txt" > "$OUT/data_extra.txt"
LC_ALL=C join -t $'\t' "$OUT/data_src.tsv" "$OUT/data_dst.tsv" | awk -F'\t' '$2 != $3' > "$OUT/data_size_diff.tsv"
nm=$(wc -l < "$OUT/data_missing.txt"); ne=$(wc -l < "$OUT/data_extra.txt"); nd=$(wc -l < "$OUT/data_size_diff.tsv")
if [ "$nm" -ne 0 ] || [ "$ne" -ne 0 ] || [ "$nd" -ne 0 ]; then
  echo "data copy check failed: $nm missing, $ne unexpected, $nd with a different size"; false
fi
echo "data copied: $(wc -l < "$OUT/data_dst.tsv") files, all matching" | tee -a "$OUT/summary.txt"
end

# From here a single item may fail without stopping the job.
trap - ERR
set +e
FAILED=0
left() { [ $((SECONDS + $1)) -le "$SCRIPT_BUDGET" ]; }

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
wait_gpu_idle() {
  for _ in $(seq 30); do [ "$(gpu_used)" -lt 1024 ] && return 0; sleep 1; done
  echo "warning: GPU still has $(gpu_used) MiB in use" | tee -a "$OUT/summary.txt"
}
start_smi() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$1" & SMI_PID=$!; }
stop_smi()  { kill "$SMI_PID" 2>/dev/null; wait "$SMI_PID" 2>/dev/null; SMI_PID=""; sort -n "$1" | tail -1; }

# ---------------------------------------------------------------- stage 4: boundaries
begin boundaries
timeout 600 python scripts/boundary_stats.py --data "$WORK/mix16k" --windows 2048 --out "$OUT/boundaries.json" \
  > "$OUT/boundaries.txt" 2>&1 || { echo "boundary stats FAILED" | tee -a "$OUT/summary.txt"; FAILED=1; }
end

# ---------------------------------------------------------------- stage 5: timing
begin timing
cat > "$WORK/timed_train.py" <<'EOF'
import json, runpy, signal, sys, time
T_START = time.perf_counter()
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
out, warm, argv = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
signal.signal(signal.SIGTERM, lambda *a: sys.exit(124))
marks, steps, mem = {}, [], {}
_compile = torch.compile
def compile_marked(*a, **k):
    marks.setdefault("compile_called_s", time.perf_counter() - T_START)
    return _compile(*a, **k)
torch.compile = compile_marked
def hook(opt, args, kwargs):
    torch.cuda.synchronize()
    steps.append(time.perf_counter() - T_START)
    if len(steps) == warm:
        mem["warm_peak_alloc"] = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
register_optimizer_step_post_hook(hook)
sys.argv = ["hybridlm.train"] + argv
err = None
try:
    runpy.run_module("hybridlm.train", run_name="__main__", alter_sys=True)
except BaseException as e:
    err = repr(e)
    raise
finally:
    if torch.cuda.is_available():
        mem["steady_peak_alloc"] = torch.cuda.max_memory_allocated()
        mem["steady_peak_reserved"] = torch.cuda.max_memory_reserved()
    try:
        import torch._dynamo as dyn
        marks["recompiles"] = int(dyn.utils.counters["stats"]["unique_graphs"])
    except Exception:
        pass
    json.dump(dict(marks=marks, step_end_s=steps, mem_bytes=mem, error=err,
                   total_s=time.perf_counter() - T_START), open(out, "w"))
EOF
# name | variant | loader flags | model overrides. Masked (the S2 runs) first; then unmasked.
cat > "$WORK/runs.txt" <<'EOF'
T_m|T||{"doc_mask": true}
B1_m|B1||{"doc_mask": true}
B2_m|B2||{"doc_mask": true}
C2_m|C2||{"doc_mask": true, "write_budget": 0.5}
C3_m|C3||{"doc_mask": true, "route_budget": 0.5}
A0lanes_m|A0|--loader lanes --carry-state true|{"doc_mask": true}
C2lanes_m|C2|--loader lanes --carry-state true|{"doc_mask": true, "write_budget": 0.5}
C2bank_m|C2|--loader lanes --carry-state true|{"doc_mask": true, "write_budget": 0.5, "bank_size": 1024, "bank_scope": "doc"}
T_u|T||{}
B1_u|B1||{}
B2_u|B2||{}
C2_u|C2||{"write_budget": 0.5}
C3_u|C3||{"route_budget": 0.5}
A0lanes_u|A0|--loader lanes --carry-state true|{}
C2lanes_u|C2|--loader lanes --carry-state true|{"write_budget": 0.5}
C2bank_u|C2|--loader lanes --carry-state true|{"write_budget": 0.5, "bank_size": 1024, "bank_scope": "doc"}
EOF
while IFS='|' read -r name v loader mo; do
  if ! left $((RUN_TIMEOUT + 420)); then   # keep room for stages 6-8
    echo "timing $name SKIPPED: not enough time left in the job budget" | tee -a "$OUT/summary.txt"
    FAILED=1; continue
  fi
  wait_gpu_idle
  start_smi "$WORK/smi_$name.txt"
  t0=$SECONDS
  # shellcheck disable=SC2086
  timeout --kill-after=30 "$RUN_TIMEOUT" python "$WORK/timed_train.py" "$OUT/timing_$name.json" "$WARM" \
    --variant "$v" --size 20m --data "$WORK/mix16k" $loader --model-overrides "$mo" \
    --seq-len 2048 --batch-size 32 --lr 3e-3 --seed 0 --tokens 1e9 --stop-after "$STEPS" \
    --log-every 10 --eval-every 100000 --ckpt-every 100000 --compile true --out "$WORK/run_$name" \
    > "$OUT/train_$name.txt" 2>&1 < /dev/null
  rc=$?
  wall=$((SECONDS - t0))
  peak=$(stop_smi "$WORK/smi_$name.txt")
  echo "timing $name exit=$rc wall_s=$wall gpu_peak_MiB=$peak" | tee -a "$OUT/summary.txt"
  echo "{\"gpu_peak_MiB\": ${peak:-null}, \"exit\": $rc, \"wall_s\": $wall}" > "$OUT/timing_${name}_gpu.json"
  cp "$WORK/run_$name/log.jsonl" "$OUT/log_$name.jsonl" 2>/dev/null
  case "$name" in C2lanes_m|C2bank_m) ;; *) rm -rf "$WORK/run_$name" ;; esac  # keep two for stage 6
  [ $rc -eq 0 ] || FAILED=1
done < "$WORK/runs.txt"
end

# ---------------------------------------------------------------- stage 6: decode and PM-2 memory
begin decode
for name in C2lanes_m C2bank_m; do
  ck="$WORK/run_$name/ckpt.pt"
  if [ ! -f "$ck" ] || ! left 400; then
    echo "decode $name SKIPPED (no checkpoint or no time)" | tee -a "$OUT/summary.txt"; FAILED=1; continue
  fi
  wait_gpu_idle
  timeout --kill-after=20 360 python scripts/run_evals.py --ckpt "$ck" --data "$WORK/mix16k" --suites efficiency \
    --contexts 4096,16384 --out "$OUT/decode_$name.json" > "$OUT/decode_$name.txt" 2>&1 < /dev/null
  rc=$?; echo "decode $name exit=$rc" | tee -a "$OUT/summary.txt"; [ $rc -eq 0 ] || FAILED=1
done
if [ -f "$WORK/run_C2bank_m/ckpt.pt" ]; then
  timeout 300 python - "$WORK/run_C2bank_m/ckpt.pt" "$WORK/mix16k" "$OUT/bank_file.json" > "$OUT/bank_file.txt" 2>&1 <<'EOF'
import json, os, sys
import numpy as np, torch
from hybridlm import memory
from hybridlm.config import ModelConfig
from hybridlm.data import read_meta
from hybridlm.model import HybridLM
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
m = HybridLM(ModelConfig.from_dict(ck["model_cfg"])).cuda().to(torch.bfloat16).eval()
m.load_state_dict(ck["model"])
meta = read_meta(sys.argv[2])
code = np.memmap(os.path.join(sys.argv[2], "val_code.bin"), dtype=np.dtype(meta["dtype"]), mode="r")
code = np.asarray(code[: 8 * 2048 * 4])
code = code[code != meta["eos_id"]]  # one long session: no document boundary clears the bank
W = min(2048, len(code) // 8)
st = m.new_state()
with torch.no_grad():   # fill the bank over 8 windows of real code, then save it
    for w in range(8):
        x = torch.from_numpy(code[w * W:(w + 1) * W].astype(np.int64))[None].cuda()
        m(x, state=st)
m.save_banks(st, "/tmp/s0_bank.pt")
mem = memory.bank_memory(st)
res = dict(file_bytes=os.path.getsize("/tmp/s0_bank.pt"), tensor_bytes=mem["inference_bytes"],
           diagnostic_bytes=mem["diagnostic_bytes"], limit_bytes=4_000_000,
           within_limit=os.path.getsize("/tmp/s0_bank.pt") <= 4_000_000 and mem["inference_bytes"] <= 4_000_000,
           fill=[float(s["bank_valid"].float().mean()) for s in st if s is not None and "bank_k" in s])
loaded = m.load_banks("/tmp/s0_bank.pt")
res["round_trip_equal"] = all(torch.equal(loaded[i][k].cpu(), st[i][k].cpu()) for i, s in enumerate(st)
                              if s is not None and "bank_k" in s for k in memory.bank_keys(s, diagnostics=False))
json.dump(res, open(sys.argv[3], "w"), indent=1); print(res)
EOF
  rc=$?
  echo "bank file exit=$rc" | tee -a "$OUT/summary.txt"
  [ $rc -eq 0 ] || FAILED=1
  # validate the result, not only record it: any failed check makes S0 exit non-zero
  python - "$OUT/bank_file.json" <<'EOF' 2>&1 | tee -a "$OUT/summary.txt"
import json, math, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"bank file check FAILED: no readable result ({e!r})"); sys.exit(1)
num = lambda k: isinstance(r.get(k), int) and not isinstance(r.get(k), bool)
pos = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
checks = {
    "round_trip_equal is true": r.get("round_trip_equal") is True,
    "within_limit is true": r.get("within_limit") is True,
    "file_bytes <= 4,000,000": num("file_bytes") and 0 < r["file_bytes"] <= 4_000_000,
    "tensor_bytes <= 4,000,000": num("tensor_bytes") and 0 < r["tensor_bytes"] <= 4_000_000,
    "diagnostic_bytes is the integer 0 (inference bank only)": num("diagnostic_bytes") and r["diagnostic_bytes"] == 0,
    "file_bytes >= tensor_bytes": num("file_bytes") and num("tensor_bytes") and r["file_bytes"] >= r["tensor_bytes"],
    "fill: two finite, strictly positive numbers, one per C2 layer":
        isinstance(r.get("fill"), list) and len(r["fill"]) == 2 and all(pos(v) for v in r["fill"]),
}
for k, ok in checks.items():
    print(f"bank file check {'ok' if ok else 'FAILED'}: {k}")
sys.exit(0 if all(checks.values()) else 1)
EOF
  [ "${PIPESTATUS[0]}" -eq 0 ] || FAILED=1
else
  echo "bank file check FAILED: no C2bank_m checkpoint" | tee -a "$OUT/summary.txt"; FAILED=1
fi
end

# ---------------------------------------------------------------- stage 7: C3 executed work
begin c3
for be in flex blocked; do
  left 240 || { echo "c3 $be SKIPPED (no time)" | tee -a "$OUT/summary.txt"; FAILED=1; continue; }
  timeout 240 python scripts/profile_c3.py --size 20m --lens 2048,16384 --rates 0.25,0.5,1.0 --backend "$be" \
    --device cuda --reps 10 --out "$OUT/c3_$be.json" > "$OUT/c3_$be.txt" 2>&1 < /dev/null
  rc=$?; echo "c3 $be exit=$rc" | tee -a "$OUT/summary.txt"; [ $rc -eq 0 ] || FAILED=1
done
end

# ---------------------------------------------------------------- stage 8: summary
begin summary
python - "$OUT" "$WARM" <<'EOF' | tee -a "$OUT/summary.txt"
import json, statistics, sys
from pathlib import Path
out, warm = Path(sys.argv[1]), int(sys.argv[2])
TOK_PER_STEP, FULL_STEPS, PRICE, EVAL_USD = 32 * 2048, 15259, 1.80, 0.25  # 1e9 tokens
import os
names = [l.split("|")[0] for l in open(os.path.join(os.environ["WORK"], "runs.txt")).read().split("\n") if l]
rows = {}
for n in names:
    r = {}
    t = out / f"timing_{n}.json"
    if (out / f"timing_{n}_gpu.json").exists():
        r.update(json.loads((out / f"timing_{n}_gpu.json").read_text()))
    if t.exists():
        d = json.loads(t.read_text())
        s = d["step_end_s"]
        if len(s) > warm + 1:
            dts = [b - a for a, b in zip(s[warm:-1], s[warm + 1:])]
            mean = statistics.fmean(dts)
            r.update(steady_steps=len(dts), s_per_step=round(mean, 4), tok_per_s=round(TOK_PER_STEP / mean),
                     s_per_step_range=[round(min(dts), 4), round(max(dts), 4)],
                     compile_overhead_s=round(s[warm - 1] - (d["marks"].get("compile_called_s") or 0) - warm * statistics.median(dts), 1),
                     projected_run_h=round(FULL_STEPS * mean / 3600, 2),
                     projected_run_usd=round(FULL_STEPS * mean / 3600 * PRICE + EVAL_USD, 2))
        r["peak_alloc_GiB"] = round(d["mem_bytes"].get("steady_peak_alloc", 0) / 2**30, 2)
        r["recompiles"] = d["marks"].get("recompiles")
        r["error"] = d.get("error")
    rows[n] = r
mask_cost = {}
for n in names:
    if n.endswith("_m") and (n[:-2] + "_u") in rows:
        a, b = rows[n].get("tok_per_s"), rows[n[:-2] + "_u"].get("tok_per_s")
        if a and b:
            mask_cost[n[:-2]] = dict(masked_tok_per_s=a, unmasked_tok_per_s=b, slowdown=round(b / a - 1, 3),
                                     over_15pct=b / a - 1 > 0.15)
# architecture cost: throughput ratios of unmasked layouts (random loader against B1; lane
# layouts against A0 on lanes, and the bank against C2 on lanes)
arch_cost = {}
for n, ref in (("T_u", "B1_u"), ("B2_u", "B1_u"), ("C2_u", "B1_u"), ("C3_u", "B1_u"),
               ("C2lanes_u", "A0lanes_u"), ("C2bank_u", "A0lanes_u"), ("C2bank_u", "C2lanes_u"),
               ("A0lanes_u", "B1_u")):
    a, b = rows.get(n, {}).get("tok_per_s"), rows.get(ref, {}).get("tok_per_s")
    if a and b:
        arch_cost[f"{n}_vs_{ref}"] = round(a / b, 3)
# PM-2 inference memory at each decode context: the breakdown for C2 on lanes (E5-c) and C2
# with the bank (E5), and the additional peak memory decoding with the bank needs
def decode_rows(name):
    f = out / f"decode_{name}.json"
    if not f.exists():
        return {}
    res = {}
    for d in json.loads(f.read_text()).get("efficiency", {}).get("decode", []):
        if "error" in d:
            res[d["context"]] = {"error": d["error"]}
            continue
        peaks = [r.get("peak_incremental_bytes") for r in d.get("runs", []) if r.get("peak_incremental_bytes") is not None]
        res[d["context"]] = dict(kv_bytes=d.get("kv_bytes"), recurrent_state_bytes=d.get("recurrent_state_bytes"),
                                 bank_inference_bytes=d.get("bank_inference_bytes"),
                                 bank_diagnostic_bytes=d.get("bank_diagnostic_bytes"),
                                 commit_buffer_bytes=d.get("commit_buffer_bytes"),
                                 peak_incremental_bytes=max(peaks) if peaks else None,
                                 latency_median_s=d.get("latency_median_s"), latency_p95_s=d.get("latency_p95_s"))
    return res
dec_c, dec_b = decode_rows("C2lanes_m"), decode_rows("C2bank_m")
pm2_memory = {}
for ctx in sorted(set(dec_c) | set(dec_b)):
    c, b = dec_c.get(ctx, {}), dec_b.get(ctx, {})
    r = {"E5c_C2lanes": c, "E5_C2bank": b}
    if b.get("bank_inference_bytes") is not None:
        r["bank_within_4MB"] = b["bank_inference_bytes"] <= 4_000_000
        r["counted_extra_bytes"] = (b["bank_inference_bytes"] + (b.get("commit_buffer_bytes") or 0)
                                    + (b.get("kv_bytes") or 0) - (c.get("kv_bytes") or 0))
    if b.get("peak_incremental_bytes") is not None and c.get("peak_incremental_bytes") is not None:
        r["additional_peak_incremental_bytes"] = b["peak_incremental_bytes"] - c["peak_incremental_bytes"]
    pm2_memory[ctx] = r
extra = {}
for f in ("boundaries.json", "bank_file.json", "decode_C2lanes_m.json", "decode_C2bank_m.json", "c3_flex.json", "c3_blocked.json"):
    if (out / f).exists():
        extra[f] = json.loads((out / f).read_text())
# S2 cost: each of the 12 runs is costed from the timing run of its layout. Eight are timed
# with exactly their own configuration; four are PROXIES, timed with a related configuration
# (another learning rate, write budget or carry setting): estimates, not measurements.
s2_runs = [  # (S2 run, timing run used, timed with its own configuration?, difference if not)
    ("E0_T_lr1e-3", "T_m", False, "timed at lr 3e-3"),
    ("E0_T_lr3e-3", "T_m", True, ""),
    ("B1_masked", "B1_m", True, ""),
    ("B2_masked", "B2_m", True, ""),
    ("E1_C2_b0.5", "C2_m", True, ""),
    ("E2_C2_b0.25", "C2_m", False, "timed at write budget 0.5"),
    ("E3_C3_r0.5", "C3_m", True, ""),
    ("E4c_A0_lanes_reset", "A0lanes_m", False, "timed with carried state"),
    ("E4_A0_lanes_carry", "A0lanes_m", True, ""),
    ("E5r_C2_b0.5_lanes_reset", "C2lanes_m", False, "timed with carried state"),
    ("E5c_C2_b0.5_lanes", "C2lanes_m", True, ""),
    ("E5_C2_b0.5_bank1024", "C2bank_m", True, ""),
]
s2_cost = [dict(run=r, timing=t, measured_config=m, proxy_note=note or None,
                estimate_usd=rows.get(t, {}).get("projected_run_usd")) for r, t, m, note in s2_runs]
vals = [c["estimate_usd"] for c in s2_cost]
measured = [c["estimate_usd"] for c in s2_cost if c["measured_config"]]
summary = dict(timing=rows, masking_cost=mask_cost, architecture_cost=arch_cost, pm2_inference_memory=pm2_memory,
               s2_cost_estimates=s2_cost,
               s2_total_estimate_usd=None if None in vals else round(sum(vals), 2),
               s2_total_note="estimate: 4 of the 12 runs are costed from a proxy timing run (see s2_cost_estimates)",
               s2_own_config_usd=None if None in measured else round(sum(measured), 2), extra=extra)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
for n, r in rows.items():
    print(n, {k: r.get(k) for k in ("tok_per_s", "projected_run_usd", "peak_alloc_GiB", "recompiles", "exit")})
print("masking cost", mask_cost)
print("architecture cost", arch_cost)
for ctx, r in pm2_memory.items():
    b = r["E5_C2bank"]
    print(f"PM-2 decode memory at {ctx}: bank {b.get('bank_inference_bytes')} B (within 4 MB: {r.get('bank_within_4MB')}), "
          f"commit buffer {b.get('commit_buffer_bytes')} B, KV {b.get('kv_bytes')} B vs {r['E5c_C2lanes'].get('kv_bytes')} B, "
          f"counted extra {r.get('counted_extra_bytes')} B, peak incremental {b.get('peak_incremental_bytes')} B vs "
          f"{r['E5c_C2lanes'].get('peak_incremental_bytes')} B: additional {r.get('additional_peak_incremental_bytes')} B")
for c in s2_cost:
    tag = "timed with its own configuration" if c["measured_config"] else f"PROXY ({c['proxy_note']})"
    print(f"S2 {c['run']}: ${c['estimate_usd']} from {c['timing']}, {tag}")
print("S2 total estimate USD (12 runs incl. evaluation; 4 proxies):", summary["s2_total_estimate_usd"],
      "| the 8 runs timed with their own configuration:", summary["s2_own_config_usd"])
EOF
end

echo "S0_DONE failed=$FAILED elapsed_s=$SECONDS" | tee -a "$OUT/summary.txt"
exit $FAILED
