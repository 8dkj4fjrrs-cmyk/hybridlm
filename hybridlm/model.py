"""HybridLM: one model class for every variant, selected by ``ModelConfig.layout``."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .layers.attention import Attention, cache_entries
from .layers.common import RMSNorm, SwiGLU
from .layers.recurrent import RWKV7, GatedDeltaNet

ATTN_KIND = {"A": "full", "W": "window", "N": "sparse", "S": "selective", "Q": "routed"}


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

    def forward(self, x, cache=None, v_first=None):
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

    def new_cache(self):
        return [dict() for _ in self.blocks]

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
    def forward(self, input_ids, labels=None, cache=None, loss_mask=None):
        """input_ids: [B, T]. labels: [B, T] next-token targets (-100 = ignore).

        Returns a dict with logits, and when labels are given: loss (LM loss),
        aux_loss (C2/C3 budget losses, or None) and total (what to backprop).
        """
        x = self.embed(input_ids)
        v_first = None
        for i, blk in enumerate(self.blocks):
            x, v_first = blk(x, cache=None if cache is None else cache[i], v_first=v_first)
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

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens: int, eos_id: int | None = None, use_cache: bool = True,
                 stop_ids: set[int] | None = None):
        """Greedy decoding. input_ids: [1, T]. Returns the generated ids [1, n]."""
        assert input_ids.shape[0] == 1, "generate() decodes one sequence at a time"
        was_training = self.training
        self.eval()
        stop = set(stop_ids or ())
        if eos_id is not None:
            stop.add(eos_id)
        out = []
        if use_cache and self.supports_cache:
            cache = self.new_cache()
            logits = self(input_ids, cache=cache)["logits"][:, -1]
            for _ in range(max_new_tokens):
                nxt = logits.argmax(-1, keepdim=True)
                out.append(nxt)
                if nxt.item() in stop:
                    break
                logits = self(nxt, cache=cache)["logits"][:, -1]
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

    @staticmethod
    def cache_report(cache, cfg: ModelConfig, bytes_per_elem: int = 2):
        """Actual KV entries and bytes held by a filled cache (batch size 1)."""
        per_tok = 2 * cfg.attn_kv_heads * cfg.attn_head_dim * bytes_per_elem
        entries = [cache_entries(c) for c in cache]
        rec = sum(c["S"].numel() * 4 for c in cache if "S" in c)
        return {"kv_entries_per_layer": entries, "kv_bytes": sum(entries) * per_tok, "recurrent_state_bytes": rec}
