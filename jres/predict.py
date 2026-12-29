"""Predict and refine first-order triplets from a complex hybrid NPZ file."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import channels, read_sample
from .fit import estimate_singlet, refine
from .model import Initializer
from .runtime import load_checkpoint, select_device


@torch.no_grad()
def initialize(model, signal, *, physical=False, count=None, threshold=0.5):
    """Return selected candidate parameters and probabilities in matching order."""
    device = model.bank.f.device
    x = torch.from_numpy(channels(signal)).to(device)[None]
    m = model.cfg.model
    if count is not None and not 0 <= count <= m.slots:
        raise ValueError("Requested count outside checkpoint slots.")
    if not 0 <= threshold <= 1:
        raise ValueError("Probability threshold must be in [0, 1].")
    if physical:
        if count is None:
            raise ValueError("Set --count for physics-only initialization.")
        _, _, prior = model.bank(x)
        indices = model.proposals(prior)[0, :count].cpu().numpy()
        centers = model.bank.centers.cpu().numpy()
        js = model.bank.j.cpu().numpy()
        theta = np.column_stack(
            (
                centers[indices % len(centers)],
                js[indices // len(centers)],
                np.full(count, m.filter_gamma),
                np.full(count, m.filter_rate),
            )
        )
        return theta, [None] * count
    result = model(x)
    probability = result["presence"][0].sigmoid().cpu().numpy()
    theta = result["theta"][0].cpu().numpy().astype(float)
    order = np.argsort(-probability)
    selected = order[:count] if count is not None else order[probability[order] >= threshold]
    return theta[selected], probability[selected].tolist()


def describe(fit, origin, probabilities):
    peaks = []
    for index in np.argsort(fit.theta[:, 0]):
        center, j, gamma, rate = fit.theta[index]
        c = fit.coefficients[index]
        peaks.append(
            {
                "candidate": int(index),
                "presence_score": probabilities[index],
                "center_hz": float(center + origin),
                "j_hz": float(j),
                "hwhm_hz": float(gamma),
                "fwhm_hz": float(2 * gamma),
                "rate_per_s": float(rate),
                "amplitude": float(abs(c)),
                "phase_rad": float(np.angle(c)),
            }
        )
    return {
        "triplets": peaks,
        "relative_residual": fit.relative_residual,
        "singlets": [
            {
                "center_hz": float(nu + origin),
                "hwhm_hz": float(gamma),
                "rate_per_s": float(rate),
                "amplitude": float(abs(c)),
                "phase_rad": float(np.angle(c)),
            }
            for (nu, gamma, rate), c in zip(fit.nuisance_shapes, fit.nuisance_coefficients)
        ],
        "linear_rank": fit.rank,
        "condition": fit.condition if np.isfinite(fit.condition) else None,
        "success": fit.success,
        "message": fit.message,
        "nfev": fit.nfev,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--checkpoint", type=Path)
    method.add_argument("--physical", action="store_true")
    parser.add_argument("--config", default="config.toml", help="Only for --physical.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-nfev", type=int, default=80)
    singlet_mode = parser.add_mutually_exclusive_group()
    singlet_mode.add_argument("--ignore-singlets", action="store_true")
    singlet_mode.add_argument(
        "--fit-singlet",
        action="store_true",
        help="Estimate one singlet from the data, ignoring NPZ annotations.",
    )
    parser.add_argument("--device", default="auto", choices=["cpu", "auto", "mps", "cuda"])
    args = parser.parse_args()
    device = select_device(args.device)
    if args.physical:
        model = Initializer(Config.load(args.config)).to(device).eval()
    else:
        model = load_checkpoint(args.checkpoint, device)
    sample = read_sample(args.input, model.cfg)
    nuisance = None if args.ignore_singlets else sample.singlets
    theta, scores = initialize(
        model, sample.signal, physical=args.physical, threshold=args.threshold, count=args.count
    )
    if args.fit_singlet:
        nuisance = estimate_singlet(sample.signal, theta, model.cfg)
    initial = refine(sample.signal, theta, model.cfg, nuisance, max_nfev=0)
    fitted = refine(
        sample.signal,
        theta,
        model.cfg,
        nuisance,
        max_nfev=args.max_nfev,
        vary_singlet=args.fit_singlet,
    )
    output = {
        "mode": "physical" if args.physical else "network",
        "origin_hz": sample.origin,
        "sign": model.cfg.grid.sign,
        "fit_singlet": args.fit_singlet,
        "initial": describe(initial, sample.origin, scores),
        "refined": describe(fitted, sample.origin, scores),
    }
    text = json.dumps(output, indent=2, allow_nan=False)
    if args.out:
        if args.out.resolve() in (
            args.input.resolve(),
            args.checkpoint.resolve() if args.checkpoint else None,
        ):
            parser.error("Output path must differ from input and checkpoint.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
