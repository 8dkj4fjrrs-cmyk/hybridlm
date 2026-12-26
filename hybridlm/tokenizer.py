"""Tokenizers: a Hugging Face ``tokenizers`` BPE file, or a byte-level fallback for tests."""
from __future__ import annotations

import json
from pathlib import Path

SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>"]


class ByteTokenizer:
    """ids 0..2 are pad/bos/eos, 3..258 are raw bytes. No download needed."""

    pad_id, bos_id, eos_id = 0, 1, 2
    vocab_size = 259

    def encode(self, text: str) -> list[int]:
        return [b + 3 for b in text.encode("utf-8")]

    def decode(self, ids) -> str:
        return bytes(i - 3 for i in ids if i >= 3).decode("utf-8", errors="replace")


class HFTokenizer:
    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(path))
        self.vocab_size = self.tok.get_vocab_size()
        self.pad_id = self.tok.token_to_id("<|pad|>")
        self.bos_id = self.tok.token_to_id("<|bos|>")
        self.eos_id = self.tok.token_to_id("<|eos|>")

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)


def load_tokenizer(spec: str | Path | None):
    if spec in (None, "", "bytes"):
        return ByteTokenizer()
    return HFTokenizer(spec)


def train_bpe(texts, vocab_size: int, out_path: str | Path):
    """Train a byte-level BPE on an iterator of strings and save it as a JSON file."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(texts, trainer=trainer)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return HFTokenizer(out_path)
