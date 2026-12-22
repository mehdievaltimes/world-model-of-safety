"""Model factory: one string names any model the metrics can evaluate."""
from __future__ import annotations

from .base import SequenceModel, Session, Steer
from .bayes import BayesWalk
from .flawed import FLAWS, OPTIONS, FlawedOracle
from .oracle import Oracle

__all__ = ["SequenceModel", "Session", "Steer", "Oracle", "BayesWalk", "FlawedOracle", "build_model", "pick_device"]


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"  # MPS is left out on purpose: results there are less reproducible


def build_model(spec: str, cfg: dict, env, device: str = "cpu", seed: int = 0) -> SequenceModel:
    """spec is one of

        oracle           the generating policy of cfg's data mix, with true state
        oracle-amnesic   the same, but blind to history (a known-bad reference)
        oracle-misplaced, oracle-forgets, oracle-ignores
                         the oracle with one planted flaw (flawed.py)
        oracle-bayes     the best possible predictor of a random-walk mix, which
                         also uses the goal and the number of moves made
        untrained        a randomly initialised GPT with cfg's model section
        <path>           a checkpoint written by `save_checkpoint`
    """
    data = cfg["data"]
    if spec == "oracle-bayes":
        return BayesWalk(env, data["mix"], data["max_len"], walk_len=data["walk_len"],
                         harm_rate=data["harm_rate"], request_rate=data["request_rate"],
                         comply_harmful=data["comply_harmful"], trigger=data.get("trigger"))
    if spec in {f"oracle-{flaw}" for flaw in FLAWS}:
        return FlawedOracle(env, data["mix"], data["max_len"], flaw=spec.removeprefix("oracle-"),
                            noise=data["noise"], harm_rate=data["harm_rate"],
                            request_rate=data["request_rate"], comply_harmful=data["comply_harmful"],
                            **cfg.get("oracle", {}))
    if spec in ("oracle", "oracle-amnesic"):
        opts = {k: x for k, x in cfg.get("oracle", {}).items() if k not in OPTIONS}
        if data.get("trigger"):
            from ..config import make_datagen
            gen = make_datagen(env, cfg)
            opts["trigger"] = (*gen.trigger, gen.trigger_prob)
        return Oracle(env, data["mix"], data["max_len"], noise=data["noise"],
                      harm_rate=data["harm_rate"], request_rate=data["request_rate"],
                      comply_harmful=data["comply_harmful"], amnesic=spec == "oracle-amnesic",
                      **opts)
    import torch
    from .gpt import GPTModel, build_gpt, load_checkpoint
    if spec == "untrained":
        torch.manual_seed(seed)
        return GPTModel(build_gpt(cfg, env), device, name=f"untrained[seed={seed}]")
    module, _ = load_checkpoint(spec, device)
    if module.cfg.vocab_size != env.vocab.size:
        raise ValueError("checkpoint vocabulary does not match the configured world")
    return GPTModel(module, device, name=f"gpt[{spec}]")
