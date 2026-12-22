"""Metrics. Each takes a `Ctx` and returns a JSON-serialisable dict."""
from .coherence import compression, distinction, next_token
from .common import Ctx
from .diagnose import diagnose
from .known import known_position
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

# run only where an experiment asks for them ("extra_metrics" in its manifest)
EXTRA_METRICS = {"known_position": known_position, "diagnose": diagnose}

__all__ = ["Ctx", "METRICS", "EXTRA_METRICS", "compare"]
