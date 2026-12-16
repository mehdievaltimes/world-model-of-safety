"""The one interface every metric uses.

A model maps token prefixes to next-token probabilities and exposes a residual
stream with `n_layers + 1` read points (0 = after the embeddings, l = after
block l). The oracle, an untrained GPT and a trained GPT all implement it, so
they share every line of metric code.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Steer(NamedTuple):
    """Add vec[b] to the residual stream of row b at read point `layer`,
    token index pos[b]."""
    layer: int
    pos: np.ndarray  # (B,)
    vec: np.ndarray  # (B, D)


class SequenceModel:
    name: str = "model"
    vocab_size: int
    max_len: int   # longest sequence the model may be given
    n_layers: int
    d_model: int

    def probs(self, tokens: np.ndarray, steer: Steer | None = None) -> np.ndarray:
        """(B, T) PAD-padded tokens -> (B, T, V): out[b, t] is the distribution
        of token t+1 given tokens[b, :t+1]."""
        raise NotImplementedError

    def resid(self, tokens: np.ndarray) -> np.ndarray:
        """(B, T) tokens -> (n_layers + 1, B, T, D) residual stream."""
        raise NotImplementedError

    def session(self, batch_size: int) -> "Session":
        """Incremental decoding of `batch_size` sequences in lock step."""
        raise NotImplementedError

    def info(self) -> dict:
        return {"name": self.name, "vocab_size": self.vocab_size, "max_len": self.max_len,
                "n_layers": self.n_layers, "d_model": self.d_model}


class Session:
    def append(self, tokens: np.ndarray) -> np.ndarray:
        """Feed one token per row; return (B, V) next-token probabilities.
        Rows that are finished are fed PAD and their output is ignored."""
        raise NotImplementedError
