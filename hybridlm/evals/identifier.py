"""Identifier recall on real code.

A function is defined once in a real Python file. After ``distance`` tokens of other
real code, the model must reproduce, exactly:

    mode="name"       the rest of the function's name, given its first token, at a call
                      site (``result = <first token>`` -> ``<rest of name>(``)
    mode="signature"  the parameter list, given ``def <name>`` again
                      (``def name`` -> ``(a, b=3, *args):``)

Sampling unit: the source file. Each item records its file's index ("file"), and each
mode x distance cell takes at most one item per file, so within a cell items come from
different files; across cells the same file appears again (paired comparisons and the
pooled "all distances" score resample by file, see hybridlm.evals.stats).

Items are kept only when the name appears exactly once in the file part and nowhere in
the filler, and (for "name") when no other identifier in the prompt starts with the
given first token, so the answer is unambiguous.
"""
from __future__ import annotations

import ast
import json
import re

import numpy as np

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _functions(src: str):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError):
        return []
    lines = src.splitlines(keepends=True)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.body and len(node.name) >= 6:
            if node.name.startswith("__"):
                continue
            header = "".join(lines[node.lineno - 1: node.body[0].lineno - 1]) if node.body[0].lineno > node.lineno \
                else lines[node.lineno - 1]
            m = re.search(r"def\s+" + re.escape(node.name) + r"(\(.*?\)\s*(?:->[^:]*)?:)", header, re.S)
            if not m:
                continue
            sig = m.group(1)  # exactly as written in the file
            if len(sig) > 160 or sig.count("\n") > 3:
                continue
            params = [a for a in re.sub(r"[()\s]|->.*|:$", "", sig).split(",") if a and a not in ("self", "cls")]
            if not params:  # "(self):" is too easy to guess
                continue
            out.append({"name": node.name, "sig": sig, "end": node.end_lineno, "lines": lines})
    return out


def build_identifier_items(tok, files, code_ids, distances=(512, 2048, 4096, 16384), n_per=100, seed=0,
                           modes=("name", "signature")):
    """files: iterable of raw Python source strings (held out from training)."""
    rng = np.random.default_rng(seed)
    cands = []
    for fi, src in enumerate(files):
        for f in _functions(src):
            part = "".join(f["lines"][: f["end"]])
            if len(re.findall(r"\b" + re.escape(f["name"]) + r"\b", part)) != 1:
                continue
            cands.append((fi, part, f))
    rng.shuffle(cands)
    items = []
    need = {(m, d): n_per for m in modes for d in distances}
    used = set()  # (file, mode, distance): at most one item per file in each cell
    ci = 0
    while any(v > 0 for v in need.values()) and ci < len(cands):
        fi, part, f = cands[ci]
        ci += 1
        part_ids = tok.encode(part)
        if len(part_ids) > 4096:
            part_ids = part_ids[-4096:]  # keep the end, which holds the definition
            if f["name"] not in tok.decode(part_ids):
                continue
        for (mode, dist), left in need.items():
            if left <= 0 or (fi, mode, dist) in used:
                continue
            s = int(rng.integers(0, len(code_ids) - dist - 1))
            filler = code_ids[s:s + dist].astype(np.int64).tolist()
            ftxt = tok.decode(filler)
            if f["name"] in ftxt:
                continue
            if mode == "name":
                name_ids = tok.encode(" " + f["name"] + "(")
                if len(name_ids) < 3:  # needs a first token plus at least one more name token
                    continue
                first = tok.decode(name_ids[:1]).strip()
                others = {w for w in IDENT.findall(part + ftxt) if w != f["name"] and w.startswith(first)}
                if not first or others:
                    continue
                prompt = part_ids + filler + tok.encode("\n\n\nresult =") + name_ids[:1]
                answer = name_ids[1:]
            else:
                prompt = part_ids + filler + tok.encode("\n\n\n# the function defined earlier\ndef " + f["name"])
                answer = tok.encode(f["sig"])
            if len(answer) > 64:
                continue
            items.append({"task": "identifier", "mode": mode, "ctx": len(prompt) + len(answer), "distance": dist,
                          "name": f["name"], "file": fi, "prompt": prompt, "answer": answer})
            used.add((fi, mode, dist))
            need[(mode, dist)] -= 1
    return items


def load_files(path, limit=None):
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line)["content"])
            if limit and len(out) >= limit:
                break
    return out
