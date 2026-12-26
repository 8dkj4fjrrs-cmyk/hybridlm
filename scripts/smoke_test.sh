#!/usr/bin/env bash
# End-to-end check on any machine (CPU, Mac or GPU), no downloads needed: builds a small
# text + code mix from the local Python installation, builds the eval sets, trains a tiny
# B1 model for a few steps and runs every eval suite on it. Takes a few minutes on a laptop.
set -euo pipefail
OUT=${1:-/tmp/hybridlm_smoke}
PY=$(python -c "import sysconfig; print(sysconfig.get_paths()['stdlib'])")
mkdir -p "$OUT/text"
python - "$PY" "$OUT/text" <<'PYEOF'
import ast, glob, sys
src, out = sys.argv[1], sys.argv[2]
n = 0
for f in sorted(glob.glob(src + "/**/*.py", recursive=True)):
    try:
        t = ast.parse(open(f, encoding="utf-8").read())
    except Exception:
        continue
    docs = [ast.get_docstring(x) for x in ast.walk(t) if isinstance(x, (ast.Module, ast.FunctionDef, ast.ClassDef))]
    docs = [d for d in docs if d and len(d) > 200]
    if docs:
        open(f"{out}/{n}.txt", "w").write("\n\n".join(docs)); n += 1
print(f"{n} local text documents")
PYEOF
python scripts/prepare_data.py --out "$OUT/data" --vocab 4096 --local-text "$OUT/text/*.txt" \
    --local-code "$PY/**/*.py" --text-tokens 1e6 --code-tokens 1e6 --val-tokens 2e5 \
    --val-code-files 300 --tokenizer-docs 300
python scripts/build_eval_sets.py --data "$OUT/data" --n 4 --contexts 512,2048 --distances 256,1024
python -m hybridlm.train --variant B1 --size tiny --data "$OUT/data" --out "$OUT/run" \
    --steps 60 --seq-len 256 --batch-size 8 --lr 3e-3 --warmup-steps 10 --eval-every 30 --log-every 10
python scripts/run_evals.py --ckpt "$OUT/run/final.pt" --data "$OUT/data" \
    --suites loss,recall,identifier,efficiency --contexts 1024,4096 --seq-len 256 --out "$OUT/run/evals.json"
echo "smoke test OK: $OUT/run/evals.json"
