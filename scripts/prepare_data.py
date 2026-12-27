"""Download, tokenise and write the text + code training mix.

    pip install datasets tokenizers
    python scripts/prepare_data.py --out data/mix16k --vocab 16384 \
        --text-tokens 1e9 --code-tokens 1e9

Steps: stream both datasets from the Hugging Face Hub, train a byte-level BPE on a
sample of each (or reuse --tokenizer), then tokenise documents into
train_{text,code}.bin and val_{text,code}.bin, separated by the eos token. Held-out
code files are also saved raw to val_code_files.jsonl for the identifier-recall
eval. Everything used (dataset ids, configs, revisions, counts) goes into
meta.json, so the data can be described if a model is shared later.

Run this on a cheap CPU machine or the Mac, not on a rented GPU. At 1B + 1B tokens
it takes a few hours, mostly download and tokenisation.

Code sources:
    codeparrot   codeparrot/codeparrot-clean: Python only, ungated (default)
    stack        bigcode/the-stack-dedup: many languages; gated, so accept its terms
                 on the Hub and run `huggingface-cli login` first
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hybridlm.tokenizer import load_tokenizer, train_bpe  # noqa: E402

TEXT = dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", field="text")
CODE = {
    # read as raw json.gz lines: recent pyarrow JSON readers fail on its very large files
    # ("CAPACITY: This parser can't support a document that big")
    "codeparrot": dict(path="codeparrot/codeparrot-clean", name=None, split="train", field="content",
                       jsonl_glob="file-*.json.gz"),
    "stack": dict(path="bigcode/the-stack-dedup", name=None, data_dir="data/python", split="train", field="content"),
}


def stream(src, seed, skip=0):
    if src.get("local"):  # offline testing: a glob of local files, one document each
        import glob
        import random

        files = sorted(glob.glob(src["local"], recursive=True))
        random.Random(seed).shuffle(files)
        for f in files[skip:]:
            try:
                yield Path(f).read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
        return
    if src.get("jsonl_glob"):
        yield from stream_jsonl(src, seed, skip)
        return
    from datasets import load_dataset

    kw = dict(split=src["split"], streaming=True)
    if src.get("name"):
        kw["name"] = src["name"]
    if src.get("data_dir"):
        kw["data_dir"] = src["data_dir"]
    ds = load_dataset(src["path"], **kw).shuffle(seed=seed, buffer_size=10_000)
    for i, row in enumerate(ds):
        if i < skip:
            continue
        yield row[src["field"]]


def stream_jsonl(src, seed, skip=0, buffer_size=10_000):
    """Documents from a Hub dataset stored as json(.gz) lines, read line by line.

    Shard order is shuffled by seed and documents pass through a shuffle buffer, like
    datasets' streaming shuffle."""
    import gzip
    import io
    import random

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{src['path']}/{src['jsonl_glob']}"))
    rng = random.Random(seed)
    rng.shuffle(files)

    def lines():
        for f in files:
            with fs.open(f, "rb", block_size=8 * 2**20) as raw:
                fh = gzip.open(raw) if f.endswith(".gz") else raw
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    if line.strip():
                        yield json.loads(line)[src["field"]]

    buf, i = [], 0
    for doc in lines():
        if len(buf) < buffer_size:
            buf.append(doc)
            continue
        j = rng.randrange(buffer_size)
        doc, buf[j] = buf[j], doc
        if i >= skip:
            yield doc
        i += 1
    rng.shuffle(buf)
    for doc in buf:
        if i >= skip:
            yield doc
        i += 1


def write_tokens(docs, tok, path, max_tokens, dtype, every=1_000_000):
    n, n_docs = 0, 0
    buf = []
    with open(path, "wb") as f:
        for d in docs:
            ids = tok.encode(d)
            ids.append(tok.eos_id)
            buf.extend(ids)
            n += len(ids)
            n_docs += 1
            if len(buf) >= every:
                np.asarray(buf, dtype=dtype).tofile(f)
                buf = []
                print(f"  {path.name}: {n / 1e6:.1f}M tokens", flush=True)
            if n >= max_tokens:
                break
        if buf:
            np.asarray(buf, dtype=dtype).tofile(f)
    return n, n_docs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab", type=int, default=16384)
    p.add_argument("--tokenizer", help="reuse an existing tokenizer.json instead of training one")
    p.add_argument("--code-source", choices=list(CODE), default="codeparrot")
    p.add_argument("--local-text", help="glob of local text files instead of FineWeb-Edu (for offline tests)")
    p.add_argument("--local-code", help="glob of local code files instead of the code dataset (for offline tests)")
    p.add_argument("--text-tokens", type=float, default=1e9)
    p.add_argument("--code-tokens", type=float, default=1e9)
    p.add_argument("--val-tokens", type=float, default=5e6, help="per source")
    p.add_argument("--val-code-files", type=int, default=5000)
    p.add_argument("--tokenizer-docs", type=int, default=200_000, help="documents per source for BPE training")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    code_src = {"local": a.local_code} if a.local_code else CODE[a.code_source]
    text_src = {"local": a.local_text} if a.local_text else TEXT

    # 1. tokenizer, trained on a sample that is then skipped for train/val
    tok_path = out / "tokenizer.json"
    if a.tokenizer:
        tok = load_tokenizer(a.tokenizer)
        tok_path.write_bytes(Path(a.tokenizer).read_bytes())
        n_tok_docs = 0
    elif tok_path.exists():
        tok = load_tokenizer(tok_path)
        n_tok_docs = a.tokenizer_docs
    else:
        n_tok_docs = a.tokenizer_docs

        def sample():
            for i, t in enumerate(stream(text_src, a.seed)):
                if i >= n_tok_docs:
                    break
                yield t
            for i, c in enumerate(stream(code_src, a.seed)):
                if i >= n_tok_docs:
                    break
                yield c

        print("training tokenizer ...", flush=True)
        tok = train_bpe(sample(), a.vocab, tok_path)
    dtype = np.uint16 if tok.vocab_size <= 65535 else np.uint32

    meta = {"tokenizer": "tokenizer.json", "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
            "vocab_size": tok.vocab_size, "eos_id": tok.eos_id, "dtype": np.dtype(dtype).name,
            "seed": a.seed, "sources": {"text": text_src, "code": code_src}, "splits": {}}

    # 2. validation first (fixed), then training from the rest of the stream
    for name, src, n_train in (("text", text_src, a.text_tokens), ("code", code_src, a.code_tokens)):
        docs = stream(src, a.seed, skip=n_tok_docs)
        val_files, collecting = [], [name == "code"]

        def tee(it):
            for d in it:
                if collecting[0] and len(val_files) < a.val_code_files:
                    val_files.append(d)
                yield d

        docs = tee(docs)
        nv, dv = write_tokens(docs, tok, out / f"val_{name}.bin", a.val_tokens, dtype)
        collecting[0] = False  # raw files must come from the held-out split only
        if name == "code":
            with open(out / "val_code_files.jsonl", "w") as f:
                for d in val_files:
                    f.write(json.dumps({"content": d}) + "\n")
        nt, dt = write_tokens(docs, tok, out / f"train_{name}.bin", n_train, dtype)
        meta["splits"][name] = {"val_tokens": nv, "val_docs": dv, "train_tokens": nt, "train_docs": dt}
        (out / "meta.json").write_text(json.dumps(meta, indent=2))

    try:
        import datasets

        meta["datasets_version"] = datasets.__version__
    except Exception:
        pass
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
