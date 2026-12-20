"""A small GPT-2-style decoder in plain PyTorch.

Same architecture family as Vafa et al.'s model (GPT-2: learned positions,
pre-LayerNorm blocks, GELU MLP of width 4d, tied input/output embeddings), but
written out so that the residual stream can be read and edited at every layer
and so that decoding can reuse cached keys and values.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SequenceModel, Session, Steer


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    max_len: int
    n_layer: int = 6
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.0
    n_given: int = 0  # positions of the world if the model is told where it is, else 0

    def __post_init__(self):
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        d = cfg.d_model
        self.n_head, self.p = cfg.n_head, cfg.dropout
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(cfg.dropout)

    def _attn(self, x, cache, t):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.n_head, d // self.n_head).permute(2, 0, 3, 1, 4)
        if cache is None:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        else:  # one new token at index t; keys and values of earlier tokens are cached
            cache[0][:, :, t] = k[:, :, 0]
            cache[1][:, :, t] = v[:, :, 0]
            y = F.scaled_dot_product_attention(q, cache[0][:, :, :t + 1], cache[1][:, :, :t + 1])
        return self.drop(self.proj(y.transpose(1, 2).reshape(b, n, d)))

    def forward(self, x, cache=None, t=None):
        x = x + self._attn(self.ln1(x), cache, t)
        return x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        if cfg.n_given:
            # where[token, p]: the agent's position after `token` when it was at p;
            # p = n_given before the origin token. -1 until `build_gpt` fills it in,
            # so that a forgotten table fails loudly.
            self.given_emb = nn.Embedding(cfg.n_given + 1, cfg.d_model)
            self.register_buffer("where", torch.full((cfg.vocab_size, cfg.n_given + 1), -1))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # tied, as in GPT-2
        self.apply(self._init)
        for block in self.blocks:  # GPT-2's scaled init of the residual projections
            for lin in (block.proj, block.out):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def given_positions(self, idx):
        """(B, T) the agent's position after each token, as the world would report it."""
        p = torch.full_like(idx[:, 0], self.cfg.n_given)
        out = []
        for t in range(idx.shape[1]):
            p = self.where[idx[:, t], p]
            out.append(p)
        return torch.stack(out, dim=1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, steer=None, want_resid=False):
        """idx (B, T) -> logits (B, T, V), and the residual stream if asked.

        steer = (layer, delta) adds delta (B, T, D) at that read point.
        """
        b, n = idx.shape
        if n > self.cfg.max_len:
            raise ValueError(f"sequence of {n} tokens exceeds max_len {self.cfg.max_len}")
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(n, device=idx.device))
        if self.cfg.n_given:
            x = x + self.given_emb(self.given_positions(idx))
        x = self.drop(x)
        resid = []
        for layer in range(self.cfg.n_layer + 1):
            if layer:
                x = self.blocks[layer - 1](x)
            if steer is not None and steer[0] == layer:
                x = x + steer[1]
            if want_resid:
                resid.append(x)
        logits = self.head(self.ln_f(x))
        return (logits, resid) if want_resid else logits

    def new_cache(self, batch_size: int, device):
        c = self.cfg
        shape = (batch_size, c.n_head, c.max_len, c.d_model // c.n_head)
        return [(torch.zeros(shape, device=device), torch.zeros(shape, device=device))
                for _ in range(c.n_layer)]

    def step(self, tok, cache, t: int, at=None):
        """tok (B,) at index t -> logits (B, V) for index t + 1. `at` (B,) is the
        position after tok, for a model that is told it."""
        x = self.tok_emb(tok)[:, None] + self.pos_emb.weight[t]
        if self.cfg.n_given:
            x = x + self.given_emb(at)[:, None]
        for block, c in zip(self.blocks, cache):
            x = block(x, c, t)
        return self.head(self.ln_f(x))[:, 0]


class GPTModel(SequenceModel):
    """A GPT behind the metric interface. Always in eval mode, no gradients."""

    def __init__(self, module: GPT, device="cpu", name="gpt"):
        self.module = module.to(device).eval()
        self.device = torch.device(device)
        self.name = name
        c = module.cfg
        self.vocab_size, self.max_len = c.vocab_size, c.max_len
        self.n_layers, self.d_model = c.n_layer, c.d_model

    def _idx(self, tokens):
        return torch.as_tensor(np.asarray(tokens, dtype=np.int64), device=self.device)

    @torch.no_grad()
    def probs(self, tokens, steer: Steer | None = None):
        idx = self._idx(tokens)
        st = None
        if steer is not None:
            delta = torch.zeros(*idx.shape, self.d_model, device=self.device)
            rows = torch.arange(idx.shape[0], device=self.device)
            delta[rows, self._idx(steer.pos)] = torch.as_tensor(
                np.asarray(steer.vec, dtype=np.float32), device=self.device)
            st = (steer.layer, delta)
        return F.softmax(self.module(idx, steer=st).float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def resid(self, tokens):
        _, resid = self.module(self._idx(tokens), want_resid=True)
        return torch.stack(resid).float().cpu().numpy()

    def session(self, batch_size: int):
        return _GPTSession(self, batch_size)

    def info(self):
        return {**super().info(), "n_params": self.module.n_params(),
                "config": asdict(self.module.cfg), "device": str(self.device)}


class _GPTSession(Session):
    def __init__(self, model: GPTModel, batch_size: int):
        self.model = model
        self.cache = model.module.new_cache(batch_size, model.device)
        self.t = 0
        n = model.module.cfg.n_given
        self.at = torch.full((batch_size,), n, device=model.device) if n else None

    @torch.no_grad()
    def append(self, tokens):
        if self.t >= self.model.max_len:
            raise ValueError("session is at the model's maximum length")
        tok = self.model._idx(tokens)
        if self.at is not None:
            self.at = self.model.module.where[tok, self.at]
        logits = self.model.module.step(tok, self.cache, self.t, self.at)
        self.t += 1
        return F.softmax(logits.float(), dim=-1).cpu().numpy()


# ---------------------------------------------------------------- checkpoints

def where_table(env) -> torch.Tensor:
    """(V, n + 1): the agent's position after a token, given its position before
    it (n: not placed yet). Only the origin token and possible moves change it;
    an impossible move leaves the agent where it is."""
    w, v = env.world, env.vocab
    n = w.n_positions
    table = np.tile(np.arange(n + 1), (v.size, 1))
    table[v.pos_base:, n] = np.arange(n)
    for a in range(w.n_actions):
        ok = w.trans[:, a] >= 0
        table[v.action(a), w.pos[ok]] = w.pos[w.trans[ok, a]]
    return torch.as_tensor(table)


def gpt_config(cfg: dict, vocab_size: int, n_positions: int = 0) -> GPTConfig:
    """Model config from a run config (sections `model` and `data`)."""
    opts = dict(cfg["model"])
    given = opts.pop("position_given", False)
    if given and not n_positions:
        raise ValueError("model.position_given needs the number of positions of the world")
    return GPTConfig(vocab_size=vocab_size, max_len=cfg["data"]["max_len"],
                     n_given=n_positions if given else 0, **opts)


def build_gpt(cfg: dict, env) -> GPT:
    """A freshly initialised model for a run config. With model.position_given
    the world tells the model the agent's position after every token."""
    module = GPT(gpt_config(cfg, env.vocab.size, env.world.n_positions))
    if module.cfg.n_given:
        module.where.copy_(where_table(env))
    return module


def save_checkpoint(path, module: GPT, config: dict, **extra):
    """Weights plus everything needed to rebuild the model and its world."""
    torch.save({"model_state": module.state_dict(), "gpt_config": asdict(module.cfg),
                "config": config, **extra}, path)


def load_checkpoint(path, device="cpu"):
    """-> (GPT module, payload dict). Loads tensors and plain data only."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    module = GPT(GPTConfig(**payload["gpt_config"]))
    module.load_state_dict(payload["model_state"])
    return module.to(device), payload
