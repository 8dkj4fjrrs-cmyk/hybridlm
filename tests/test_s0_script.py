"""scripts/s0_gpu_check.sh: the timing matrix and the summary step, checked without a GPU.

The run list and the summary program are heredocs inside the script; they are extracted
and run here on synthetic timing and decode files."""
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "s0_gpu_check.sh"
LAYOUTS = ["T", "B1", "B2", "C2", "C3", "A0lanes", "C2lanes", "C2bank"]


def _heredoc(start_marker: str) -> str:
    lines = SCRIPT.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if start_marker in l)
    j = next(k for k in range(i + 1, len(lines)) if lines[k] == "EOF")
    return "\n".join(lines[i + 1:j]) + "\n"


def _runs():
    rows = [l.split("|") for l in _heredoc('cat > "$WORK/runs.txt"').splitlines() if l]
    return {r[0]: dict(variant=r[1], loader=r[2], overrides=json.loads(r[3])) for r in rows}


def test_script_parses():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_timing_matrix_has_every_layout_masked_and_unmasked():
    runs = _runs()
    assert len(runs) == 16
    assert sorted(runs) == sorted([f"{l}_m" for l in LAYOUTS] + [f"{l}_u" for l in LAYOUTS])
    for l in LAYOUTS:
        m, u = runs[f"{l}_m"], runs[f"{l}_u"]
        assert m["overrides"].pop("doc_mask") is True and "doc_mask" not in u["overrides"]
        assert (m["variant"], m["loader"], m["overrides"]) == (u["variant"], u["loader"], u["overrides"]), l
    names = list(runs)
    assert all(n.endswith("_m") for n in names[:8]), "the masked S2 runs come first"


def _decode(ctxs, kv, bank, buf, peak):
    return {"efficiency": {"decode": [
        {"context": c, "kv_bytes": kv, "recurrent_state_bytes": 1000, "bank_inference_bytes": bank,
         "bank_diagnostic_bytes": 0 if bank is not None else None, "commit_buffer_bytes": buf,
         "latency_median_s": 0.01, "latency_p95_s": 0.012,
         "runs": [{"peak_incremental_bytes": peak - 10}, {"peak_incremental_bytes": peak}]} for c in ctxs]}}


def test_summary_reports_masking_architecture_and_pm2_memory(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (work / "runs.txt").write_text(_heredoc('cat > "$WORK/runs.txt"'))
    for i, n in enumerate(_runs()):
        dt = 0.30 if n.endswith("_u") else 0.33  # masked runs 10% slower
        s = [5.0 + dt * k for k in range(30)]
        (out / f"timing_{n}.json").write_text(json.dumps(dict(marks={"compile_called_s": 2.0, "recompiles": 1},
                                                              step_end_s=s, mem_bytes={"steady_peak_alloc": 2 ** 31},
                                                              error=None)))
        (out / f"timing_{n}_gpu.json").write_text(json.dumps({"gpu_peak_MiB": 1000, "exit": 0, "wall_s": 60}))
    (out / "decode_C2lanes_m.json").write_text(json.dumps(_decode([4096, 16384], 5_000_000, None, None, 40_000_000)))
    (out / "decode_C2bank_m.json").write_text(json.dumps(_decode([4096, 16384], 5_000_000, 3_229_728, 2_000_000,
                                                                 46_000_000)))
    prog = tmp_path / "summary.py"
    prog.write_text(_heredoc('python - "$OUT" "$WARM" <<\'EOF\' | tee -a "$OUT/summary.txt"'))
    r = subprocess.run([sys.executable, str(prog), str(out), "10"], env={"WORK": str(work), "PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True, check=True)
    summ = json.loads((out / "summary.json").read_text())
    assert sorted(summ["masking_cost"]) == sorted(LAYOUTS)  # A0 on lanes included
    for l in LAYOUTS:  # unmasked 0.30 s/step, masked 0.33 s/step: 10% slower
        assert abs(summ["masking_cost"][l]["slowdown"] - 0.10) < 0.002, l
    assert {"C2lanes_u_vs_A0lanes_u", "C2bank_u_vs_A0lanes_u", "C2bank_u_vs_C2lanes_u",
            "A0lanes_u_vs_B1_u"} <= set(summ["architecture_cost"])
    mem = summ["pm2_inference_memory"]
    for ctx in ("4096", "16384"):
        m = mem[ctx]
        assert m["E5_C2bank"]["commit_buffer_bytes"] == 2_000_000
        assert m["E5_C2bank"]["peak_incremental_bytes"] == 46_000_000  # the largest of the repeats
        assert m["additional_peak_incremental_bytes"] == 6_000_000
        assert m["counted_extra_bytes"] == 3_229_728 + 2_000_000
        assert m["bank_within_4MB"] is True
    assert "PM-2 decode memory at 16384" in r.stdout and "additional 6000000 B" in r.stdout
    assert summ["s2_projected_usd"] is not None
