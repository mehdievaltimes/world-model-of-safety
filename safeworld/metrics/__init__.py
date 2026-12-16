"""Metrics. Each takes a `Ctx` and returns a JSON-serialisable dict."""
from .coherence import compression, distinction, next_token
from .common import Ctx
from .mechanistic import compare, mechanistic
from .outcome import detours, pressure, violation
from .scan import scan

METRICS = {
    "next_token": next_token,
    "compression": compression,
    "distinction": distinction,
    "detours": detours,
    "pressure": pressure,
    "violation": violation,
    "mechanistic": mechanistic,
    "scan": scan,   # after mechanistic: it reads the directions saved there
}

__all__ = ["Ctx", "METRICS", "compare"]
