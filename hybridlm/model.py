"""HybridLM: one model class for every variant, selected by ``ModelConfig.layout``."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import memory
from .config import ModelConfig
from .layers.attention import Attention, cache_entries
from .layers.common import RMSNorm, SwiGLU
from .layers.recurrent import RWKV7, GatedDeltaNet

ATTN_KIND = {"A": "full", "W": "window", "N": "sparse", "S": "selective", "Q": "routed"}
RECURRENT = ("R", "L")  # layers whose state PM-1 carries across training windows


def make_mixer(cfg: ModelConfig, ch: str, idx: int) -> nn.Module:
    if ch == "R":
        return GatedDeltaNet(cfg)
    if ch == "L":
        return GatedDeltaNet(cfg, large_state=True)
    if ch == "K":
        return RWKV7(cfg, idx)
    return Attention(cfg, ATTN_KIND[ch])


class Block(nn.Module):
    def __init__(self, cfg, ch, idx):
        super().__init__()
        self.kind = ch
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mixer = make_mixer(cfg, ch, idx)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.mlp_hidden)

    def forward(self, x, cache=None, v_first=None, resets=None, bank=None, doc_ids=None, repo_ids=None, seg=None):
        if self.kind in RECURRENT:
            h = self.mixer(self.norm1(x), cache=cache, v_first=v_first, resets=resets)
        elif self.kind == "S":
            h = self.mixer(self.norm1(x), cache=cache, bank=bank, resets=resets, doc_ids=doc_ids, repo_ids=repo_ids,
                           seg=seg)
        elif self.kind in ATTN_KIND:
            h = self.mixer(self.norm1(x), cache=cache, seg=seg)
        else:
            h = self.mixer(self.norm1(x), cache=cache, v_first=v_first)
        if isinstance(h, tuple):  # RWKV-7 passes v_first along the stack
            h, v_first = h
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, v_first


class HybridLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, ch, i) for i, ch in enumerate(cfg.layout))
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.reset_parameters()

    # ------------------------------------------------------------------
    def reset_parameters(self):
        std = self.cfg.init_std
        out_std = std / math.sqrt(2 * self.cfg.n_layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.weight.is_meta:
                    continue
                nn.init.normal_(m.weight, 0.0, out_std if getattr(m, "_is_residual_out", False) else std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding) and not m.weight.is_meta:
                nn.init.normal_(m.weight, 0.0, std)
        for m in self.modules():
            if hasattr(m, "reset_special_parameters") and m is not self:
                m.reset_special_parameters()

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        return n - self.embed.weight.numel() if non_embedding else n

    @property
    def supports_cache(self):
        return "K" not in self.cfg.layout

    def has_bank(self, i):
        return self.blocks[i].kind == "S" and self.cfg.bank_size > 0

    def new_cache(self, state=None):
        """A decode cache. With a state (PM-1 / PM-2), recurrent layers start from its carried
        state and C2 layers read its banks; ``end_session`` turns the cache back into a state."""
        if state is None:
            return [dict() for _ in self.blocks]
        cache = []
        for i, (b, st) in enumerate(zip(self.blocks, state)):
            if b.kind in RECURRENT and st is not None:
                cache.append(dict(st))
            elif self.has_bank(i) and st is not None:
                cache.append({"bank": st})
            else:
                cache.append(dict())
        return cache

    @torch.no_grad()
    def end_session(self, cache):
        """Close a decoding session: commit each C2 layer's written entries to its bank (as a
        training window's end would) and return the state to carry into the next session."""
        state = self.new_state()
        for i, (b, c) in enumerate(zip(self.blocks, cache)):
            if b.kind in RECURRENT:
                state[i] = {k: v for k, v in c.items() if k != "n"}
            elif self.has_bank(i) and "bank" in c:
                bank = c["bank"]
                if "k" in c:
                    cand = dict(k=c["kraw"], v=c["v"], p=c["bias"].exp(), mass=c["mass"], valid=c["hard"],
                                doc=c["doc"], repo=c["repo"], pos=c["pos"])
                    if "x" in c:
                        cand["h"] = c["x"]
                    mb = c.get("bank_mass", torch.zeros_like(bank["bank_usage"]))
                    memory.commit(bank, mb, cand, c["last_doc"], c["last_repo"], self.cfg.bank_scope,
                                  self.cfg.bank_usage_decay, n_tokens=c["n"])
                state[i] = bank
        return state

    # ------------------------------------------------------------------
    # PM-1: recurrent state carried across consecutive training windows of a document.
    # The state is a list with one dict per block (S and the conv tails) for recurrent blocks
    # and None for the rest; attention layers never carry anything across windows.
    # PM-2 adds a bank (memory.py) in the entry of every C2 layer when bank_size > 0.
    def new_state(self, banks: bool = True):
        """banks=False: carry recurrent state only (the PM-2 ablation "bank disabled")."""
        return [dict() if (b.kind in RECURRENT or (banks and self.has_bank(i))) else None
                for i, b in enumerate(self.blocks)]

    @staticmethod
    def detach_state(state):
        """The state to carry into the next window: same values, no autograd history."""
        return [None if s is None else {k: v.detach() for k, v in s.items()} for s in state]

    @staticmethod
    def reset_state_rows(state, rows):
        """Zero the carried state of the given batch rows (bool [B]), e.g. at a lane reset."""
        out = []
        for s in state:
            if s is None:
                out.append(None)
                continue
            out.append({k: torch.where(rows.view(-1, *[1] * (v.dim() - 1)), torch.zeros_like(v), v)
                        for k, v in s.items()})
        return out

    def aux_loss(self):
        losses = [b.mixer.aux_loss for b in self.blocks if getattr(b.mixer, "aux_loss", None) is not None]
        return sum(losses) / len(losses) if losses else None

    def gate_stats(self):
        out = {}
        for i, b in enumerate(self.blocks):
            for k, v in getattr(b.mixer, "stats", {}).items():
                out[f"L{i}.{k}"] = v
        return out

    # ------------------------------------------------------------------
    def forward(self, input_ids, labels=None, cache=None, loss_mask=None, state=None, resets=None,
                doc_ids=None, repo_ids=None):
        """input_ids: [B, T]. labels: [B, T] next-token targets (-100 = ignore).

        state (PM-1): from new_state() or the previous window; the recurrent blocks start
        from it and update it in place to this window's final state (with autograd history:
        the caller detaches it before the next window). Not used together with cache.
        resets: optional [B, T] bool, True at the first token of a new document; recurrent
        state and convolution inputs from before it are dropped.
        PM-2: the state's C2 entries hold the banks, read in this window and updated in place
        at its end. doc_ids / repo_ids [B, T] (optional) tag each token; the bank scope decides
        which entries a token may read. Without doc_ids, documents are counted from resets.

        Returns a dict with logits, and when labels are given: loss (LM loss),
        aux_loss (C2/C3 budget losses, or None) and total (what to backprop).
        """
        assert cache is None or state is None, "use either a decode cache or a carried state"
        resets, seg = self.document_segments(input_ids, resets, doc_ids, cache)
        x = self.embed(input_ids)
        v_first = None
        for i, blk in enumerate(self.blocks):
            st = state[i] if state is not None else None
            c = cache[i] if cache is not None else (st if blk.kind in RECURRENT else None)
            bank = st if (blk.kind == "S" and cache is None) else None
            x, v_first = blk(x, cache=c, v_first=v_first, resets=resets, bank=bank, doc_ids=doc_ids,
                             repo_ids=repo_ids, seg=seg)
        x = self.norm_f(x)
        w = self.embed.weight if self.lm_head is None else self.lm_head.weight
        logits = F.linear(x, w)
        out = {"logits": logits}
        if labels is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
            out["loss"] = loss
            aux = self.aux_loss() if self.training else None
            out["aux_loss"] = aux
            out["total"] = loss if aux is None else loss + self.cfg.aux_loss_weight * aux
        return out

    def document_segments(self, input_ids, resets=None, doc_ids=None, cache=None):
        """With cfg.doc_mask: (resets, seg), where seg [B, T] numbers each token's document so
        that attention can be limited to equal seg. Documents come from doc_ids, else resets,
        else cfg.eos_id in input_ids (the token after an eos starts a new document, which also
        resets the recurrent layers). Without doc_mask, or when decoding: (resets, None)."""
        if not self.cfg.doc_mask or cache is not None:
            return resets, None
        if doc_ids is not None:
            return resets, doc_ids
        if resets is None and self.cfg.eos_id is not None:
            resets = torch.zeros_like(input_ids, dtype=torch.bool)
            resets[:, 1:] = input_ids[:, :-1] == self.cfg.eos_id
        if resets is None:
            return None, None
        return resets, resets.long().cumsum(1)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens: int, eos_id: int | None = None, use_cache: bool = True,
                 stop_ids: set[int] | None = None, state: list | None = None):
        """Greedy decoding. input_ids: [1, T]. Returns the generated ids [1, n].

        state: a carried session state (PM-1 recurrent state, PM-2 banks), e.g. from
        ``load_banks`` or an earlier call. The call starts from it and replaces its contents
        with the state at the end of this session (prompt and generated tokens)."""
        assert input_ids.shape[0] == 1, "generate() decodes one sequence at a time"
        was_training = self.training
        self.eval()
        stop = set(stop_ids or ())
        if eos_id is not None:
            stop.add(eos_id)
        out = []
        assert state is None or (use_cache and self.supports_cache), "a session state needs the cached path"
        if use_cache and self.supports_cache:
            cache = self.new_cache(state)
            logits = self(input_ids, cache=cache)["logits"][:, -1]
            for _ in range(max_new_tokens):
                nxt = logits.argmax(-1, keepdim=True)
                out.append(nxt)
                if nxt.item() in stop:
                    break
                logits = self(nxt, cache=cache)["logits"][:, -1]
            if state is not None:
                state[:] = self.end_session(cache)
        else:
            ids = input_ids
            for _ in range(max_new_tokens):
                nxt = self(ids)["logits"][:, -1].argmax(-1, keepdim=True)
                out.append(nxt)
                if nxt.item() in stop:
                    break
                ids = torch.cat([ids, nxt], 1)
        self.train(was_training)
        return torch.cat(out, 1) if out else input_ids[:, :0]

    # PM-2 persistence
    def save_banks(self, state, path, row: int = 0):
        memory.save_banks(self, state, path, row)

    def load_banks(self, path, device=None):
        return memory.load_banks(self, path, device)

    def fingerprint(self):
        return memory.model_fingerprint(self)

    @staticmethod
    def cache_report(cache, cfg: ModelConfig, bytes_per_elem: int = 2):
        """Actual KV entries and bytes held by a filled cache (batch size 1)."""
        per_tok = 2 * cfg.attn_kv_heads * cfg.attn_head_dim * bytes_per_elem
        entries = [cache_entries(c) for c in cache]
        rec = sum(c["S"].numel() * 4 for c in cache if "S" in c)
        return {"kv_entries_per_layer": entries, "kv_bytes": sum(entries) * per_tok, "recurrent_state_bytes": rec}
