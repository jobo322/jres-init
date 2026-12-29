"""Paired synthetic benchmark, conditional on knowing the number of triplets."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import simulate
from .fit import estimate_singlet, refine
from .predict import initialize
from .runtime import load_checkpoint, select_device


def compare(fit, sample):
    distance = np.abs(sample.labels[:, None, :2] - fit.theta[None, :, :2]).sum(axis=2)
    truth, est = linear_sum_assignment(distance)
    errors = np.abs(fit.theta[est] - sample.labels[truth])
    true_c = sample.coefficients[truth]
    est_c = fit.coefficients[est]
    return {
        "errors": errors,
        "phase": np.abs(np.angle(est_c * true_c.conj())),
        "amp": 100 * np.abs(np.abs(est_c) / np.abs(true_c) - 1),
        "residual": fit.relative_residual,
        "nfev": fit.nfev,
        "success": fit.success,
    }


def summarize(results):
    errors = np.concatenate([r["errors"] for r in results])
    amp = np.concatenate([r["amp"] for r in results])
    phase = np.concatenate([r["phase"] for r in results])
    hits = (errors[:, :2] <= 0.25).all(axis=1)
    return {
        "triplets": len(errors),
        "hits_025": int(hits.sum()),
        "mae_center_j_gamma_rate": errors.mean(axis=0).tolist(),
        "median_amplitude_error_pct": float(np.median(amp)),
        "p90_amplitude_error_pct": float(np.percentile(amp, 90)),
        "median_phase_error_rad": float(np.median(phase)),
        "mean_relative_residual": float(np.mean([r["residual"] for r in results])),
        "median_nfev": float(np.median([r["nfev"] for r in results])),
        "successful_solves": sum(r["success"] for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=923)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--max-nfev", type=int, default=60)
    parser.add_argument(
        "--singlet", choices=["none", "known", "unknown", "estimate"], default="none"
    )
    parser.add_argument("--priors", help="Path to NH_biliares_JRES.json (optional).")
    parser.add_argument("--field-mhz", type=float, help="Override field frequency in MHz.")
    parser.add_argument(
        "--generic-fraction",
        type=float,
        help="Override generic_fraction (e.g. 0.0 for pure bile-acid evaluation).",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint, select_device(args.device))
    cfg = model.cfg
    sim_overrides = {}
    if args.priors is not None:
        sim_overrides["priors_path"] = str(Path(args.priors).expanduser())
    if args.field_mhz is not None:
        sim_overrides["field_mhz"] = args.field_mhz
    if args.generic_fraction is not None:
        sim_overrides["generic_fraction"] = args.generic_fraction
    if sim_overrides:
        cfg = replace(cfg, simulation=replace(cfg.simulation, **sim_overrides))
        cfg.check()
    if not 1 <= args.count <= cfg.model.slots or args.samples < 1:
        parser.error("Supply at least one sample and 1..slots triplets.")
    rng = np.random.default_rng(args.seed)
    report = {"settings": vars(args)}
    results = {key: ([], []) for key in ("physical", "network")}
    timings = {key: 0.0 for key in results}
    for _ in range(args.samples):
        sample = simulate(cfg, rng, count=args.count, with_singlet=args.singlet != "none")
        nuisance = sample.singlets if args.singlet == "known" else None
        for key, (before, after) in results.items():
            start = time.perf_counter()
            theta, _ = initialize(
                model, sample.signal, physical=key == "physical", count=args.count
            )
            if args.singlet == "estimate":
                nuisance = estimate_singlet(sample.signal, theta, cfg)
            initial = refine(sample.signal, theta, cfg, nuisance, max_nfev=0)
            fitted = refine(
                sample.signal,
                theta,
                cfg,
                nuisance,
                max_nfev=args.max_nfev,
                vary_singlet=args.singlet == "estimate",
            )
            timings[key] += time.perf_counter() - start
            before.append(compare(initial, sample))
            after.append(compare(fitted, sample))
    for key, (before, after) in results.items():
        report[key] = {
            "initial": summarize(before),
            "refined": summarize(after),
            "seconds_total": timings[key],
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
