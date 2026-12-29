"""Monte Carlo identifiability study for complex VARPRO on bile-acid JRES mixtures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from .bile_acids import SPECIES_ORDER, family_groups, load_priors, simulate_bile_acids
from .config import Config
from .fit import refine
from .model import Initializer
from .predict import initialize

DEFAULT_SCENARIOS = (
    ("tdca_tcdca_600", 600.0, ("TDCA", "TCDCA")),
    ("tdca_tcdca_800", 800.0, ("TDCA", "TCDCA")),
    ("mix4_600", 600.0, ("TCA", "TCDCA", "GCA", "GCDCA")),
    ("mix6_600", 600.0, SPECIES_ORDER),
    ("mix6_800", 800.0, SPECIES_ORDER),
)

SHARING_MODES = ("free", "share_j", "share_gamma", "share_j_gamma")


def perturb_initial(truth, cfg, rng, *, center_std=0.5, j_std=0.35, log_shape_std=0.25):
    """Create a realistic perturbed starting point around truth within physical bounds."""
    m = cfg.model
    start = truth.copy()
    start[:, 0] = np.clip(
        start[:, 0] + rng.normal(0.0, center_std, len(truth)), -m.center_limit, m.center_limit
    )
    start[:, 1] = np.clip(start[:, 1] + rng.normal(0.0, j_std, len(truth)), m.j_min, m.j_max)
    start[:, 2] = np.clip(
        start[:, 2] * np.exp(rng.normal(0.0, log_shape_std, len(truth))), m.gamma_min, m.gamma_max
    )
    start[:, 3] = np.clip(
        start[:, 3] * np.exp(rng.normal(0.0, log_shape_std, len(truth))), m.rate_min, m.rate_max
    )
    return start


def evaluate_fit(fit, sample):
    """Match fitted triplets to truth by (center, J) and compute per-triplet errors."""
    distance = np.abs(sample.labels[:, None, :2] - fit.theta[None, :, :2]).sum(axis=2)
    truth_idx, est_idx = linear_sum_assignment(distance)
    errors = np.abs(fit.theta[est_idx] - sample.labels[truth_idx])
    true_c = sample.coefficients[truth_idx]
    est_c = fit.coefficients[est_idx]
    amp_err_pct = 100.0 * np.abs(np.abs(est_c) / np.abs(true_c) - 1.0)
    phase_err = np.abs(np.angle(est_c * true_c.conj()))
    weakest_pos = int(np.argmin(np.abs(true_c)))
    species = tuple(sample.species[i] for i in truth_idx) if sample.species else ()
    close_mask = np.array([sp in ("TDCA", "TCDCA") for sp in species], dtype=bool)
    return {
        "errors": errors,
        "amp_err_pct": amp_err_pct,
        "weakest_amp_err_pct": float(amp_err_pct[weakest_pos]),
        "close_amp_err_pct": amp_err_pct[close_mask] if close_mask.any() else np.empty(0),
        "close_center_err": errors[close_mask, 0] if close_mask.any() else np.empty(0),
        "phase_err": phase_err,
        "residual": fit.relative_residual,
        "condition": fit.condition if np.isfinite(fit.condition) else float("inf"),
        "nfev": fit.nfev,
        "success": fit.success,
    }


def aggregate_records(records):
    """Aggregate per-trial fit records into summary statistics."""
    errors = np.concatenate([r["errors"] for r in records])
    amp = np.concatenate([r["amp_err_pct"] for r in records])
    phase = np.concatenate([r["phase_err"] for r in records])
    weakest = np.array([r["weakest_amp_err_pct"] for r in records], dtype=float)
    close_amp = np.concatenate([r["close_amp_err_pct"] for r in records])
    close_center = np.concatenate([r["close_center_err"] for r in records])
    hits_025 = (errors[:, :2] <= 0.25).all(axis=1)
    hits_050 = (errors[:, :2] <= 0.50).all(axis=1)
    finite_cond = [r["condition"] for r in records if np.isfinite(r["condition"])]
    summary = {
        "trials": len(records),
        "triplets": int(len(errors)),
        "success_rate": float(np.mean([r["success"] for r in records])),
        "hit_rate_025": float(np.mean(hits_025)),
        "hit_rate_050": float(np.mean(hits_050)),
        "mae_center_hz": float(errors[:, 0].mean()),
        "mae_j_hz": float(errors[:, 1].mean()),
        "mae_gamma_hz": float(errors[:, 2].mean()),
        "mae_rate_per_s": float(errors[:, 3].mean()),
        "median_amp_err_pct": float(np.median(amp)),
        "p90_amp_err_pct": float(np.percentile(amp, 90)),
        "median_weakest_amp_err_pct": float(np.median(weakest)),
        "median_phase_err_rad": float(np.median(phase)),
        "median_condition": float(np.median(finite_cond)) if finite_cond else None,
        "mean_relative_residual": float(np.mean([r["residual"] for r in records])),
        "median_nfev": float(np.median([r["nfev"] for r in records])),
    }
    if len(close_amp):
        summary["tdca_tcdca_median_amp_err_pct"] = float(np.median(close_amp))
        summary["tdca_tcdca_mae_center_hz"] = float(close_center.mean())
    return summary


def run_cell(
    cfg,
    priors,
    *,
    species,
    linewidth_regime,
    snr,
    trials,
    seed,
    max_nfev=60,
    sharing_modes=SHARING_MODES,
    include_physical=True,
    j_std_hz=None,
    gamma_jitter_log_std=None,
    model=None,
):
    """Run paired Monte Carlo trials comparing VARPRO sharing modes and physical init."""
    rng = np.random.default_rng(seed)
    groups = family_groups(species)
    if include_physical and model is None:
        model = Initializer(cfg).eval()

    buckets = {mode: [] for mode in sharing_modes}
    if include_physical:
        buckets["physical_free"] = []

    for _ in range(trials):
        sample = simulate_bile_acids(
            cfg,
            rng,
            stage=5,
            species=species,
            with_singlet=False,
            priors=priors,
            linewidth_regime=linewidth_regime,
            snr=snr,
            j_std_hz=j_std_hz,
            gamma_jitter_log_std=gamma_jitter_log_std,
        )
        start = perturb_initial(sample.labels, cfg, rng)
        for mode in sharing_modes:
            sj = groups if mode in ("share_j", "share_j_gamma") else None
            sg = groups if mode in ("share_gamma", "share_j_gamma") else None
            fit = refine(
                sample.signal,
                start,
                cfg,
                max_nfev=max_nfev,
                share_j=sj,
                share_gamma=sg,
            )
            buckets[mode].append(evaluate_fit(fit, sample))

        if include_physical:
            phys_start, _ = initialize(model, sample.signal, physical=True, count=len(species))
            phys_fit = refine(sample.signal, phys_start, cfg, max_nfev=max_nfev)
            buckets["physical_free"].append(evaluate_fit(phys_fit, sample))

    return {key: aggregate_records(records) for key, records in buckets.items()}


def _worker_run_task(task):
    import torch

    torch.set_num_threads(1)
    cfg = Config.from_dict(task["cfg_dict"])
    priors = load_priors(task["priors_path"])
    summary = run_cell(
        cfg,
        priors,
        species=tuple(task["species"]),
        linewidth_regime=task["linewidth_regime"],
        snr=task["snr"],
        trials=task["trials"],
        seed=task["seed"],
        max_nfev=task["max_nfev"],
        include_physical=task["include_physical"],
        j_std_hz=task["j_std_hz"],
        gamma_jitter_log_std=task["gamma_jitter_log_std"],
    )
    return {
        "scenario": task["scenario"],
        "field_mhz": task["field_mhz"],
        "species": list(task["species"]),
        "linewidth_regime": task["linewidth_regime"],
        "snr": task["snr"],
        "heterogeneity": task["heterogeneity"],
        "methods": summary,
    }


def run_study(
    base_cfg,
    priors,
    *,
    scenarios=DEFAULT_SCENARIOS,
    regimes=("narrow", "broad"),
    snrs=(20.0, 5.0),
    trials=15,
    seed=2026,
    max_nfev=60,
    include_physical=True,
    include_homogeneous_check=True,
    workers=1,
):
    """Run the full bile-acid VARPRO Monte Carlo identifiability study."""
    tic = time.perf_counter()
    tasks = []
    cell_idx = 0
    for name, field_mhz, species in scenarios:
        cfg = replace(
            base_cfg,
            simulation=replace(base_cfg.simulation, mode="bile_acids", field_mhz=field_mhz),
        )
        cfg.check()
        for regime in regimes:
            for snr in snrs:
                cell_idx += 1
                tasks.append(
                    {
                        "scenario": name,
                        "field_mhz": field_mhz,
                        "species": list(species),
                        "linewidth_regime": regime,
                        "snr": snr,
                        "heterogeneity": "realistic",
                        "trials": trials,
                        "seed": [seed, cell_idx],
                        "max_nfev": max_nfev,
                        "include_physical": include_physical,
                        "j_std_hz": None,
                        "gamma_jitter_log_std": None,
                        "cfg_dict": cfg.as_dict(),
                        "priors_path": str(priors.path),
                    }
                )

    if include_homogeneous_check:
        for name, field_mhz, species in (
            ("tdca_tcdca_600", 600.0, ("TDCA", "TCDCA")),
            ("mix6_600", 600.0, SPECIES_ORDER),
        ):
            cfg = replace(
                base_cfg,
                simulation=replace(base_cfg.simulation, mode="bile_acids", field_mhz=field_mhz),
            )
            cfg.check()
            for regime in regimes:
                cell_idx += 1
                tasks.append(
                    {
                        "scenario": name,
                        "field_mhz": field_mhz,
                        "species": list(species),
                        "linewidth_regime": regime,
                        "snr": min(snrs),
                        "heterogeneity": "near_homogeneous",
                        "trials": trials,
                        "seed": [seed, 1000 + cell_idx],
                        "max_nfev": max_nfev,
                        "include_physical": False,
                        "j_std_hz": 0.05,
                        "gamma_jitter_log_std": 0.03,
                        "cfg_dict": cfg.as_dict(),
                        "priors_path": str(priors.path),
                    }
                )

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_worker_run_task, tasks))
    else:
        shared_model = Initializer(base_cfg).eval() if include_physical else None
        results = []
        for task in tasks:
            cfg = Config.from_dict(task["cfg_dict"])
            summary = run_cell(
                cfg,
                priors,
                species=tuple(task["species"]),
                linewidth_regime=task["linewidth_regime"],
                snr=task["snr"],
                trials=task["trials"],
                seed=task["seed"],
                max_nfev=task["max_nfev"],
                include_physical=task["include_physical"],
                j_std_hz=task["j_std_hz"],
                gamma_jitter_log_std=task["gamma_jitter_log_std"],
                model=shared_model,
            )
            results.append(
                {
                    "scenario": task["scenario"],
                    "field_mhz": task["field_mhz"],
                    "species": task["species"],
                    "linewidth_regime": task["linewidth_regime"],
                    "snr": task["snr"],
                    "heterogeneity": task["heterogeneity"],
                    "methods": summary,
                }
            )

    return {
        "settings": {
            "trials": trials,
            "seed": seed,
            "max_nfev": max_nfev,
            "regimes": list(regimes),
            "snrs": list(snrs),
            "workers": workers,
            "priors_path": str(priors.path),
            "seconds_total": round(time.perf_counter() - tic, 2),
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config_biliares.toml")
    parser.add_argument("--priors", help="Path to NH_biliares_JRES.json (optional).")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-nfev", type=int, default=60)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=[name for name, _, _ in DEFAULT_SCENARIOS],
        default=[name for name, _, _ in DEFAULT_SCENARIOS],
    )
    parser.add_argument(
        "--regimes", nargs="+", choices=["narrow", "broad"], default=["narrow", "broad"]
    )
    parser.add_argument("--snrs", nargs="+", type=float, default=[20.0, 5.0])
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--no-physical", action="store_true")
    parser.add_argument("--no-homogeneous-check", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    selected_scenarios = tuple(s for s in DEFAULT_SCENARIOS if s[0] in set(args.scenarios))
    cfg = Config.load(args.config)
    priors = load_priors(args.priors or cfg.simulation.priors_path or None)
    report = run_study(
        cfg,
        priors,
        scenarios=selected_scenarios,
        regimes=tuple(args.regimes),
        snrs=tuple(args.snrs),
        trials=args.trials,
        seed=args.seed,
        max_nfev=args.max_nfev,
        include_physical=not args.no_physical,
        include_homogeneous_check=not args.no_homogeneous_check,
        workers=max(1, args.workers),
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
