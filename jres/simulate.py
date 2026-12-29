"""Create a reproducible example and its ground truth."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import Config
from .data import simulate, write_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--singlet", action="store_true")
    parser.add_argument("--origin", type=float, default=None)
    parser.add_argument("--priors", help="Path to NH_biliares_JRES.json (optional).")
    parser.add_argument("--field-mhz", type=float, help="Spectrometer frequency in MHz (optional).")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    sim_overrides = {}
    if args.priors is not None:
        sim_overrides["priors_path"] = str(Path(args.priors).expanduser())
    if args.field_mhz is not None:
        sim_overrides["field_mhz"] = args.field_mhz
    if sim_overrides:
        cfg = replace(cfg, simulation=replace(cfg.simulation, **sim_overrides))
    count = args.count
    if count is None and cfg.simulation.mode == "generic":
        count = 1
    if count is not None and count > cfg.model.slots:
        cfg = replace(cfg, model=replace(cfg.model, slots=count))
    cfg.check()
    sample = simulate(
        cfg, np.random.default_rng(args.seed), count=count, with_singlet=args.singlet
    )
    if args.origin is not None:
        sample.origin = args.origin
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_sample(args.output, sample, cfg)
    header = "Truth: center_Hz, J_Hz, HWHM_Hz, R_s^-1, amplitude, phase_rad"
    if sample.species:
        header += ", species"
    print(header)
    for i, (params, c) in enumerate(zip(sample.labels, sample.coefficients)):
        row = [params[0] + sample.origin, *params[1:], abs(c), np.angle(c)]
        line = " ".join(f"{value:.5f}" for value in row)
        if sample.species and i < len(sample.species):
            line += f" {sample.species[i]}"
        print(line)


if __name__ == "__main__":
    main()
