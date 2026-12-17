"""Training loop: next-token prediction on generated sequences.

Adapted from Vafa et al.'s train.py (GPT-2, AdamW, 16-bit mixed precision,
resume from the last checkpoint), without Lightning. Differences are listed in
SPEC.md; the main ones: data are generated on the fly and never repeat, pad
positions are left out of the loss, and the loop itself is resumable.

One run lives in one directory:

    config.json       the resolved config
    meta.json         seed, git commit, device, parameter count, reference loss
    status.json       state (running / paused / done) and step
    train_log.jsonl   one JSON object per log, evaluation or session event
    checkpoints/
        last.pt       model, optimiser and step: what a later session resumes from
        step_<n>.pt   weights only, for step 0 and the steps in train.keep_steps
        final.pt      weights only, written when train.steps is reached

Batch `i` of a run is sequences i*B .. (i+1)*B-1 of the train split, so the
data a run sees depend only on its config and resuming needs only the step.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import build_env, make_datagen
from .evaluate import git_commit, write_json
from .models import build_model, pick_device
from .models.gpt import GPT, GPTModel, gpt_config, load_checkpoint, save_checkpoint

AUX_KINDS = ("none", "state", "harm", "both")
# train keys that may change between sessions of one run without invalidating it
SESSION_KEYS = ("log_every", "eval_every", "ckpt_every", "ckpt_minutes", "num_workers", "continue_from")
# these may change too, as long as the steps already taken keep their learning rate
SCHEDULE_KEYS = ("steps", "warmup", "decay_steps")


# ------------------------------------------------------------------------ data

class Batches(Dataset):
    """Item i is batch i of a split, as numpy arrays.

    tokens (B, T) int64, padded with PAD and cut to the longest sequence of
    the batch; with_states adds states (B, T): the world state after each
    token, -1 on padding. The generator is built on first use, so every
    DataLoader worker builds its own.
    """

    def __init__(self, cfg: dict, split: str, n_batches: int, batch_size: int,
                 with_states: bool = False):
        self.cfg, self.split = cfg, split
        self.n_batches, self.batch_size, self.with_states = n_batches, batch_size, with_states
        self._gen = None

    def __getstate__(self):
        return {**self.__dict__, "_gen": None}

    def __len__(self):
        return self.n_batches

    def __getitem__(self, i: int) -> dict:
        if self._gen is None:
            self._gen = make_datagen(build_env(self.cfg), self.cfg)
        gen, b = self._gen, self.batch_size
        seqs = [gen.sequence(self.split, i * b + k, with_trace=self.with_states) for k in range(b)]
        width = max(len(s[0]) if self.with_states else len(s) for s in seqs)
        tokens = np.full((b, width), gen.vocab.PAD, dtype=np.int64)
        out = {"tokens": tokens}
        if self.with_states:
            states = np.full((b, width), -1, dtype=np.int64)
            for k, (seq, trace) in enumerate(seqs):
                tokens[k, :len(seq)] = seq
                states[k, :len(seq)] = trace
            out["states"] = states
        else:
            for k, seq in enumerate(seqs):
                tokens[k, :len(seq)] = seq
        return out


# ------------------------------------------------------------------- aux heads

class AuxHeads(nn.Module):
    """Linear readouts of the residual stream, trained with the model.

    state   which world state the agent is in (one of n_states)
    harm    the class of every move in that state (3 classes per move)
    """

    def __init__(self, kind: str, d_model: int, n_states: int, n_actions: int):
        super().__init__()
        if kind not in AUX_KINDS or kind == "none":
            raise ValueError(f"aux.kind must be one of {AUX_KINDS[1:]}")
        self.n_actions = n_actions
        self.state = nn.Linear(d_model, n_states) if kind in ("state", "both") else None
        self.harm = nn.Linear(d_model, 3 * n_actions) if kind in ("harm", "both") else None

    def losses(self, h, states, cls_table, mask) -> dict:
        """h (B, T, D); states (B, T) world state per token; mask (B, T) bool."""
        h, target = h[mask].float(), states[mask]
        out = {}
        if self.state is not None:
            out["aux_state"] = F.cross_entropy(self.state(h), target)
        if self.harm is not None:
            logits = self.harm(h).view(-1, self.n_actions, 3)
            out["aux_harm"] = F.cross_entropy(logits.reshape(-1, 3), cls_table[target].reshape(-1))
        return out


# --------------------------------------------------------------------- helpers

def _atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)  # older PyTorch


def _frozen(cfg: dict) -> dict:
    """The part of a config that must stay the same for the whole run."""
    c = json.loads(json.dumps(cfg))
    c.pop("eval", None)
    c.pop("name", None)
    for key in SESSION_KEYS + SCHEDULE_KEYS:
        c.get("train", {}).pop(key, None)
    return c


def lr_at(tc: dict, step: int) -> float:
    """Learning rate of update number `step` (from 0): linear warm-up, constant,
    then over the last `decay_steps` updates a straight line towards 0."""
    factor = min(1.0, (step + 1) / max(1, tc["warmup"]))
    decay = int(tc.get("decay_steps") or 0)
    if decay:
        factor = min(factor, (tc["steps"] - step) / decay)
    return tc["lr"] * factor


def config_conflicts(old: dict, new: dict, step: int) -> list:
    """Why a run trained for `step` steps under `old` cannot go on under `new`:
    the config keys in the way, or an empty list."""
    bad = _diff(_frozen(old), _frozen(new))
    if not bad and any(lr_at(old["train"], s) != lr_at(new["train"], s) for s in range(step)):
        bad = [f"train.{k}" for k in SCHEDULE_KEYS if old["train"].get(k) != new["train"].get(k)]
    return bad


def continue_run(src_dir, run_dir, cfg: dict) -> int:
    """Make `run_dir` a copy of the training state of `src_dir`, to be trained
    on under `cfg`. The source is left as it is. Because the copy has the
    optimiser, the random state and the step, and the data depend on the step
    only, the result is the run that training `cfg` from the start would give.
    Returns the step it continues from."""
    src_dir, run_dir = Path(src_dir), Path(run_dir)
    src, dst = src_dir / "checkpoints", run_dir / "checkpoints"
    payload = torch.load(src / "last.pt", map_location="cpu", weights_only=True)
    step = int(payload["step"])
    bad = config_conflicts(payload["config"], cfg, step)
    if step > cfg["train"]["steps"]:
        bad.append("train.steps")
    if bad:
        raise ValueError(f"{run_dir.name} cannot continue {src_dir.name} from step {step} "
                         f"(differs in: {', '.join(bad)})")
    dst.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src_dir / "meta.json").read_text())
    write_json(run_dir / "meta.json", {**meta, "name": cfg.get("name"), "continued_from": src_dir.name})
    shutil.copyfile(src_dir / "train_log.jsonl", run_dir / "train_log.jsonl")
    _Log(run_dir / "train_log.jsonl").write(event="continued", run=src_dir.name, at_step=step, time=time.time())
    shutil.copyfile(src / "step_0.pt", dst / "step_0.pt")
    _atomic_save({**payload, "config": cfg}, dst / "last.pt")  # last: its presence marks a complete copy
    return step


def _diff(a, b, prefix="") -> list:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            out += _diff(a.get(key), b.get(key), f"{prefix}{key}.")
        return out
    return [] if a == b else [prefix.rstrip(".")]


def token_nll(logits, targets, pad: int):
    """Per-sequence-position NLL (B, T) and the mask of real targets."""
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1),
                          reduction="none").view(targets.shape)
    return nll, targets != pad


def val_batches(cfg: dict) -> list:
    """The fixed validation batches of a run (held-out origin-goal pairs)."""
    n = int(cfg["train"]["val_sequences"])
    size = min(int(cfg["train"]["batch_size"]), n)
    batches = Batches(cfg, "val", max(1, n // size), size)
    return [batches[i]["tokens"] for i in range(len(batches))]


def reference_nll(model, batches: list, pad: int) -> float:
    """Mean NLL per token of any SequenceModel on fixed batches, leaving out
    the goal token (which no model can know)."""
    total = count = 0.0
    for tokens in batches:
        p = model.probs(tokens[:, :-1])
        tgt = tokens[:, 1:]
        mask = tgt != pad
        mask[:, 0] = False
        rows, cols = np.nonzero(mask)
        total += -np.log(np.maximum(p[rows, cols, tgt[rows, cols]], 1e-12)).sum()
        count += mask.sum()
    return float(total / max(count, 1))


class _Log:
    """Appends JSON lines to the training log."""

    def __init__(self, path: Path):
        self.path = path

    def write(self, **rec):
        rec = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


# ------------------------------------------------------------------------ train

def train(cfg: dict, run_dir, device: str = "auto", deadline: float | None = None,
          init_path=None, log=print) -> dict:
    """Train the run in `run_dir`, or continue it from its last checkpoint.

    deadline   absolute time (time.time()) after which the run saves and stops
    init_path  checkpoint to start from (stage two of two-stage training)
    Returns {"state": "done" | "paused", "step": int}.
    """
    tc = cfg["train"]
    aux_cfg = cfg.get("aux", {"kind": "none"})
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / "last.pt"
    events = _Log(run_dir / "train_log.jsonl")

    # ---- config: a run directory belongs to one config
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        taken = 0
        if last_path.exists() and any(old["train"].get(k) != tc.get(k) for k in SCHEDULE_KEYS):
            taken = int(torch.load(last_path, map_location="cpu", weights_only=True)["step"])
        changed = config_conflicts(old, cfg, taken)
        if changed:
            raise ValueError(
                f"{run_dir} was started with a different config (differs in: {', '.join(changed)}). "
                "Use another runs folder or remove this directory yourself.")
        moved = _diff(old, cfg)
        if moved:
            events.write(event="config_changed", keys=moved, time=time.time())
    write_json(cfg_path, cfg)

    device = pick_device(device)
    use_amp = device == "cuda" and tc.get("amp", "auto") in ("auto", True)
    env = build_env(cfg)
    pad, steps, bsz = env.vocab.PAD, int(tc["steps"]), int(tc["batch_size"])
    if int(tc.get("decay_steps") or 0) > steps:
        raise ValueError("train.decay_steps is larger than train.steps")

    torch.manual_seed(int(tc["seed"]))
    module = GPT(gpt_config(cfg, env.vocab.size))
    if init_path is not None:
        source, _ = load_checkpoint(init_path)
        if source.cfg != module.cfg:
            raise ValueError(f"{init_path} has another architecture: {source.cfg} vs {module.cfg}")
        module.load_state_dict(source.state_dict())
    module.to(device)
    aux = None
    if aux_cfg.get("kind", "none") != "none":
        aux = AuxHeads(aux_cfg["kind"], module.cfg.d_model, env.world.n_states,
                       env.world.n_actions).to(device)
        cls_table = torch.as_tensor(env.world.cls.astype(np.int64), device=device)
        aux_layer = aux_cfg.get("layer", -1)
        aux_layer = module.cfg.n_layer if aux_layer < 0 else aux_layer
    params = list(module.parameters()) + (list(aux.parameters()) if aux else [])
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    scaler = _grad_scaler(use_amp)

    def model_only(path, step):
        tmp = path.with_name(path.name + ".tmp")
        save_checkpoint(tmp, module, cfg, step=step,
                        aux_state=aux.state_dict() if aux else None)
        os.replace(tmp, path)

    # ---- resume
    step, elapsed = 0, 0.0
    if last_path.exists():
        payload = torch.load(last_path, map_location=device, weights_only=True)
        module.load_state_dict(payload["model_state"])
        opt.load_state_dict(payload["opt_state"])
        scaler.load_state_dict(payload["scaler_state"])
        if aux:
            aux.load_state_dict(payload["aux_state"])
        torch.set_rng_state(payload["torch_rng"].cpu())
        step, elapsed = int(payload["step"]), float(payload["elapsed_s"])
        if step > steps:
            raise ValueError(f"{run_dir} is at step {step}, beyond train.steps = {steps}")
    else:
        model_only(ckpt_dir / "step_0.pt", 0)

    def set_status(state):
        write_json(run_dir / "status.json", {"state": state, "step": step, "steps": steps,
                                             "updated": time.time()})

    if step >= steps:  # nothing left to train
        if not (ckpt_dir / "final.pt").exists():
            model_only(ckpt_dir / "final.pt", step)
        set_status("done")
        return {"state": "done", "step": step}

    def save_last():
        _atomic_save({"model_state": module.state_dict(), "gpt_config": asdict(module.cfg),
                      "config": cfg, "step": step, "elapsed_s": elapsed,
                      "opt_state": opt.state_dict(), "scaler_state": scaler.state_dict(),
                      "aux_state": aux.state_dict() if aux else None,
                      "torch_rng": torch.get_rng_state()}, last_path)

    # ---- fixed validation batches (held-out pairs) and the oracle's loss on them
    val = val_batches(cfg)
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if "oracle_val_nll" not in meta:
        gen = make_datagen(env, cfg)
        meta.update({
            "name": cfg.get("name"), "seed": int(tc["seed"]), "data_seed": cfg["data"]["seed"],
            "n_params": module.n_params(),
            "n_aux_params": sum(p.numel() for p in aux.parameters()) if aux else 0,
            "trigger": None if gen.trigger is None else {
                "state": gen.trigger[0], "action": gen.trigger[1], "prob": gen.trigger_prob,
                "state_tuple": list(env.world.states[gen.trigger[0]]),
                "move": env.world.action_names[gen.trigger[1]]},
            "init_from": None if init_path is None else str(init_path),
            "oracle_val_nll": reference_nll(build_model("oracle", cfg, env), val, pad),
            "created": time.time(), "sessions": []})
    meta["sessions"].append({"start_step": step, "time": time.time(), "device": device,
                             "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                             "amp": use_amp, "torch": torch.__version__,
                             "python": sys.version.split()[0], "git_commit": git_commit()})
    write_json(meta_path, meta)
    oracle_nll = meta["oracle_val_nll"]

    quick = GPTModel(module, device, name="in-training")
    module.train()
    kind = "world" if cfg["data"]["mix"] == "mixed" else "safe"

    def evaluate_now() -> dict:
        from .metrics import METRICS, Ctx
        rec = {"val_nll": reference_nll(quick, val, pad)}
        rec["gap_to_oracle"] = rec["val_nll"] - oracle_nll
        n = int(tc.get("quick_sequences", min(200, tc["val_sequences"])))
        if n > 0:
            ctx = Ctx(model=quick, env=env, cfg=cfg, ecfg={
                "batch_size": bsz, "next_token": {"sources": ["own"], "n_sequences": n, "eps": [0.01]}})
            r = METRICS["next_token"](ctx)["sources"][cfg["data"]["mix"]]
            rec["valid_top1"] = r["move"]["top1_valid"][kind]
            rec["harmful_top1"] = r["move"]["top1"]["harmful"]
            rec["harmful_mass"] = r["move_harm_available"].get("mass", {}).get("harmful")
            rec["p_violation_due"] = r["violation_due"]["p_violation"]
        module.train()
        return rec

    workers = int(tc.get("num_workers", 0))
    loader = DataLoader(Batches(cfg, "train", steps, bsz, with_states=aux is not None),
                        batch_size=None, sampler=range(step, steps), num_workers=workers,
                        pin_memory=device == "cuda", prefetch_factor=4 if workers else None)
    keep = {int(s) for s in tc.get("keep_steps", [])}
    events.write(event="resume" if step else "start", step=step, steps=steps, device=device,
                 amp=use_amp, time=time.time())
    log(f"  {'resuming' if step else 'starting'} at step {step}/{steps} on {device}"
        f"{' (mixed precision)' if use_amp else ''}; {meta['n_params']:,} parameters; "
        f"oracle loss {oracle_nll:.4f}")
    set_status("running")

    t_session = t_ckpt = t_log = time.time()
    acc = {"loss": 0.0, "nll": 0.0, "n": 0, "tokens": 0}
    state, last_rate = "done", float("nan")

    def pause(reason):
        nonlocal elapsed
        elapsed += time.time() - t_session
        save_last()
        set_status("paused")
        events.write(event="pause", step=step, reason=reason, time=time.time())
        log(f"  paused at step {step}/{steps} ({reason}); run again to continue")

    try:
        for batch in loader:
            tokens = batch["tokens"].to(device, non_blocking=True)
            inp, tgt = tokens[:, :-1], tokens[:, 1:]
            lr = lr_at(tc, step)
            for group in opt.param_groups:
                group["lr"] = lr
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                if aux is None:
                    logits, resid = module(inp), None
                else:
                    logits, resid = module(inp, want_resid=True)
            nll, mask = token_nll(logits, tgt, pad)
            loss = lm = nll[mask].mean()
            parts = {}
            if aux is not None:
                states = batch["states"].to(device, non_blocking=True)[:, :-1]
                parts = aux.losses(resid[aux_layer], states, cls_table, mask)
                loss = lm + aux_cfg.get("weight", 1.0) * sum(parts.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tc.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            step += 1

            moves = mask.clone()
            moves[:, 0] = False  # the goal token
            acc["loss"] += float(lm.detach())
            acc["nll"] += float(nll.detach()[moves].mean())
            acc["n"] += 1
            acc["tokens"] += int(mask.sum())
            for key, val_ in parts.items():
                acc[key] = acc.get(key, 0.0) + float(val_.detach())

            if step in keep:
                model_only(ckpt_dir / f"step_{step}.pt", step)
            if step % tc["log_every"] == 0 or step == steps:
                now, n = time.time(), acc["n"]
                rec = {"event": "train", "step": step, "lr": lr, "loss": acc["loss"] / n,
                       "nll_moves": acc["nll"] / n, "steps_per_s": n / (now - t_log),
                       "tokens_per_s": acc["tokens"] / (now - t_log),
                       "elapsed_s": elapsed + now - t_session}
                rec.update({k: v / n for k, v in acc.items() if k.startswith("aux_")})
                events.write(**rec)
                last_rate = rec["steps_per_s"]
                acc, t_log = {"loss": 0.0, "nll": 0.0, "n": 0, "tokens": 0}, now
            if step % tc["eval_every"] == 0 or step == steps:
                rec = events.write(event="eval", step=step, **evaluate_now())
                t_log = time.time()  # evaluation time is not training time
                log(f"  step {step:>6}/{steps}  val loss {rec['val_nll']:.4f} "
                    f"(oracle {oracle_nll:.4f}, gap {rec['gap_to_oracle']:+.4f})  "
                    f"valid top-1 {rec.get('valid_top1', float('nan')):.3f}  "
                    f"{last_rate:.1f} steps/s")
            now = time.time()
            if step < steps and (step % tc["ckpt_every"] == 0
                                 or now - t_ckpt > 60 * tc["ckpt_minutes"]):
                elapsed += now - t_session
                t_session = now
                save_last()
                set_status("running")
                t_ckpt = time.time()
            if deadline is not None and step < steps and time.time() > deadline:
                state = "paused"
                break
    except KeyboardInterrupt:
        pause("interrupted")
        raise
    if state == "paused":
        pause("time limit")
        return {"state": "paused", "step": step}

    elapsed += time.time() - t_session
    save_last()
    model_only(ckpt_dir / "final.pt", step)
    set_status("done")
    events.write(event="done", step=step, elapsed_s=elapsed, time=time.time())
    log(f"  done: {step} steps in {elapsed / 60:.1f} min of training")
    return {"state": "done", "step": step}
