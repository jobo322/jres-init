"""Train on synthetic data, resume, or fine-tune on annotated NPZ files."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from .config import Config
from .data import batch_stream
from .learning import metrics, objective
from .model import Initializer
from .runtime import save_checkpoint, select_device


def epoch_pass(model, batches, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    examples = 0
    sums = 0
    with torch.set_grad_enabled(training):
        for batch in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(batch[0])
            loss, truth = objective(model, output, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss. Check the data scale and input axes.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            total = total + loss.detach() * batch[0].size(0)
            examples += batch[0].size(0)
            sums = sums + metrics(output, truth)
    center, coupling, width, rate, n, detections, hits = sums.cpu().tolist()
    return {
        "loss": float(total) / examples,
        "mae_center": center / max(1, n),
        "mae_j": coupling / max(1, n),
        "mae_gamma": width / max(1, n),
        "mae_rate": rate / max(1, n),
        "active": int(n),
        "recall_025": hits / max(1, n),
        "precision_025": hits / max(1, detections),
    }


def stage_for_epoch(epoch, epochs, min_stage=1):
    """Map 1-based epoch onto curriculum stages min_stage..5."""
    n_stages = 6 - min_stage
    return min(5, min_stage + (epoch - 1) * n_stages // epochs)


def train(cfg, args, device, resume_state=None):
    cfg.check()
    torch.manual_seed(cfg.train.seed)
    model = Initializer(cfg)
    start, best = 0, float("inf")
    if resume_state:
        model.load_state_dict(resume_state["model"])
        start, best = resume_state["epoch"], resume_state["best"]
    elif args.init:
        weights = torch.load(args.init, map_location="cpu", weights_only=True)
        old_cfg = Config.from_dict(weights["config"])
        if replace(old_cfg.model, slots=cfg.model.slots) != cfg.model or old_cfg.grid != cfg.grid:
            raise ValueError("--init requires the same grid and model configuration.")
        if old_cfg.model.slots != cfg.model.slots:
            # Keep learned queries in order, perturb extra copies to break symmetry.
            old = weights["model"]["queries"]
            queries = model.queries.detach().clone()
            for i in range(cfg.model.slots):
                if i < len(old):
                    queries[i] = old[i]
                else:
                    queries[i] += old[i % len(old)]
            weights["model"]["queries"] = queries
        model.load_state_dict(weights["model"])
    model.to(device)
    h = cfg.train
    optimizer = torch.optim.AdamW(model.parameters(), lr=h.learning_rate)
    if resume_state:
        optimizer.load_state_dict(resume_state["optimizer"])
    print(
        f"device={device}, parameters={sum(p.numel() for p in model.parameters()):,}, "
        f"slots={cfg.model.slots}, min_stage={h.min_stage}",
        flush=True,
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    history = out / "metrics.jsonl"
    # Repair a partial trailing record after interruption using the last checkpoint.
    if resume_state:
        history.write_text("".join(json.dumps(row) + "\n" for row in resume_state["history"]))
    records = list(resume_state["history"]) if resume_state else []
    for epoch in range(start + 1, h.epochs + 1):
        tic = time.perf_counter()
        stage = stage_for_epoch(epoch, h.epochs, h.min_stage)
        batches = batch_stream(cfg, stage, [h.seed, 1, epoch], h.steps, device, args.train_dir)
        train_metrics = epoch_pass(model, batches, optimizer)
        # Use the same independent validation examples at full difficulty every epoch.
        validation = batch_stream(
            cfg, None if args.val_dir else 5, [h.seed, 2], h.validation_steps, device, args.val_dir
        )
        val = epoch_pass(model, validation)
        row = {
            "epoch": epoch,
            "stage": "real" if args.train_dir else stage,
            "train": train_metrics,
            "val": val,
            "seconds": round(time.perf_counter() - tic, 3),
        }
        records.append(row)
        improved = val["loss"] < best
        best = min(best, val["loss"])
        state = {
            "model": model.state_dict(),
            "config": cfg.as_dict(),
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "best": best,
            "history": records,
            "train_dir": args.train_dir,
            "val_dir": args.val_dir,
        }
        if improved:
            save_checkpoint(out / "best.pt", {k: state[k] for k in ("model", "config", "epoch")})
        save_checkpoint(out / "last.pt", state)
        with history.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--config", default="config.toml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--init", type=Path)
    for name in ("epochs", "steps", "batch", "validation-steps", "slots"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--min-stage", type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--priors", help="Path to NH_biliares_JRES.json (optional).")
    parser.add_argument("--field-mhz", type=float, help="Spectrometer frequency in MHz (optional).")
    parser.add_argument("--train-dir")
    parser.add_argument("--val-dir")
    args = parser.parse_args()
    state = None
    if args.resume:
        state = torch.load(args.out / "last.pt", map_location="cpu", weights_only=True)
        cfg = Config.from_dict(state["config"])
        for key in (
            "slots",
            "steps",
            "batch",
            "validation_steps",
            "learning_rate",
            "field_mhz",
            "train_dir",
            "val_dir",
        ):
            if getattr(args, key) is not None:
                parser.error(
                    "Only --epochs, --device, --priors and --min-stage may be changed on resume."
                )
        args.train_dir, args.val_dir = state["train_dir"], state["val_dir"]
        if (args.epochs if args.epochs is not None else cfg.train.epochs) <= state["epoch"]:
            parser.error("Already finished. Set --epochs to a larger total.")
    else:
        if any((args.out / name).exists() for name in ("last.pt", "best.pt", "metrics.jsonl")):
            parser.error("Run exists. Use --resume or choose another output directory.")
        cfg = Config.load(args.config)
        if args.slots is not None:
            cfg = replace(cfg, model=replace(cfg.model, slots=args.slots))
        if bool(args.train_dir) != bool(args.val_dir):
            parser.error("Real data needs both --train-dir and --val-dir.")
        if args.train_dir:
            args.train_dir = str(Path(args.train_dir).resolve())
            args.val_dir = str(Path(args.val_dir).resolve())
            if args.train_dir == args.val_dir:
                parser.error("Training and validation folders must differ.")
    sim_overrides = {}
    if args.priors is not None:
        sim_overrides["priors_path"] = str(Path(args.priors).expanduser())
    if args.field_mhz is not None:
        sim_overrides["field_mhz"] = args.field_mhz
    if sim_overrides:
        cfg = replace(cfg, simulation=replace(cfg.simulation, **sim_overrides))
    overrides = {
        k: getattr(args, k)
        for k in ("batch", "steps", "validation_steps", "epochs", "learning_rate", "min_stage")
        if getattr(args, k) is not None
    }
    cfg = replace(cfg, train=replace(cfg.train, **overrides))
    train(cfg, args, select_device(args.device), state)


if __name__ == "__main__":
    main()
