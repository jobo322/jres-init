"""Hierarchical literature-guided generator for conjugated bile acid NH triplets."""

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from .physics import basis

TAURINE_SPECIES = ("TCA", "TDCA", "TCDCA")
GLYCINE_SPECIES = ("GCA", "GDCA", "GCDCA")
SPECIES_ORDER = TAURINE_SPECIES + GLYCINE_SPECIES
FAMILIES = {"taurine": TAURINE_SPECIES, "glycine": GLYCINE_SPECIES}
SPECIES_TO_FAMILY = {sp: fam for fam, members in FAMILIES.items() for sp in members}
DEFAULT_PRIORS_ENV = "JRES_BILE_PRIORS"


@dataclass(frozen=True)
class FamilyTemplate:
    mu_ppm: float
    span_ppm: float
    alpha: float | None


@dataclass(frozen=True)
class TraceTemplate:
    trace_id: int
    taurine: FamilyTemplate
    glycine: FamilyTemplate

    @property
    def is_complete(self) -> bool:
        return self.taurine.alpha is not None and self.glycine.alpha is not None


@dataclass(frozen=True)
class ConcentrationProfile:
    sample_id: int
    approx_mmol_l: dict[str, float | None]
    near_axis: tuple[str, ...]

    @property
    def present(self) -> tuple[str, ...]:
        return tuple(sp for sp in SPECIES_ORDER if self.approx_mmol_l.get(sp) is not None)

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(sp for sp in SPECIES_ORDER if self.approx_mmol_l.get(sp) is None)


@dataclass(frozen=True)
class BileAcidPriors:
    path: Path
    traces: tuple[TraceTemplate, ...]
    alpha_ranges: dict[str, tuple[float, float, float]]  # family -> (min, max, median)
    fwhm_medians_hz: dict[str, float]
    profiles: tuple[ConcentrationProfile, ...]

    @property
    def complete_traces(self) -> tuple[TraceTemplate, ...]:
        return tuple(t for t in self.traces if t.is_complete)

    @property
    def complete_profiles(self) -> tuple[ConcentrationProfile, ...]:
        return tuple(p for p in self.profiles if len(p.present) == len(SPECIES_ORDER))

    @property
    def four_species_profiles(self) -> tuple[ConcentrationProfile, ...]:
        return tuple(p for p in self.profiles if len(p.present) == 4)


def family_groups(species) -> np.ndarray:
    """Return integer family IDs (0=taurine, 1=glycine) for a sequence of species names."""
    mapping = {"taurine": 0, "glycine": 1}
    return np.array([mapping[SPECIES_TO_FAMILY[sp]] for sp in species], dtype=int)


def resolve_priors_path(path=None) -> Path:
    """Locate NH_biliares_JRES.json via explicit path, env var, or standard locations."""
    if path:
        candidate = Path(path).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"Bile-acid priors file not found: {candidate}")
        return candidate.resolve()

    env_path = os.environ.get(DEFAULT_PRIORS_ENV, "").strip()
    if env_path:
        candidate = Path(env_path).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(
                f"{DEFAULT_PRIORS_ENV} points to missing file: {candidate}"
            )
        return candidate.resolve()

    candidates = (
        Path.cwd() / "NH_biliares_JRES.json",
        Path(__file__).resolve().parents[1] / "NH_biliares_JRES.json",
        Path.home() / "triplet-finder" / "NH_biliares_JRES.json",
        Path("/content/drive/MyDrive/triplet-finder/NH_biliares_JRES.json"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate NH_biliares_JRES.json. Pass priors_path/--priors or set "
        f"{DEFAULT_PRIORS_ENV}. Searched: {searched}"
    )


def _parse_family_template(centers: dict, members: tuple[str, str, str]) -> FamilyTemplate:
    c1, c2, c3 = centers[members[0]], centers[members[1]], centers[members[2]]
    if c1 is None or c3 is None:
        raise ValueError(f"Outer family peaks {members[0]}/{members[2]} must be present.")
    span = float(c1 - c3)
    if span <= 0:
        raise ValueError(f"Invalid non-positive span for {members}: {span}")
    alpha = float((c1 - c2) / span) if c2 is not None else None
    return FamilyTemplate(mu_ppm=float(c1), span_ppm=span, alpha=alpha)


@lru_cache(maxsize=8)
def _load_priors_cached(resolved_str: str) -> BileAcidPriors:
    path = Path(resolved_str)
    raw = json.loads(path.read_text(encoding="utf-8"))
    fig2 = raw["figure_2"]
    traces = []
    for entry in fig2["traces"]:
        centers = entry["center_ppm"]
        traces.append(
            TraceTemplate(
                trace_id=int(entry["trace_top_to_bottom"]),
                taurine=_parse_family_template(centers, TAURINE_SPECIES),
                glycine=_parse_family_template(centers, GLYCINE_SPECIES),
            )
        )
    if not traces:
        raise ValueError(f"{path}: figure_2.traces is empty.")

    mpf = fig2["middle_position_fraction"]
    alpha_ranges = {
        fam: (float(mpf[fam]["min"]), float(mpf[fam]["max"]), float(mpf[fam]["median"]))
        for fam in ("taurine", "glycine")
    }
    fwhm_summary = fig2["summary_decoupled_apparent_fwhm_Hz"]
    fwhm_medians_hz = {sp: float(fwhm_summary[sp]["median"]) for sp in SPECIES_ORDER}

    profiles = []
    for entry in raw["figures_3_and_4a"]["profiles"]:
        conc = {
            sp: (None if entry["approx_mmol_L"][sp] is None else float(entry["approx_mmol_L"][sp]))
            for sp in SPECIES_ORDER
        }
        profiles.append(
            ConcentrationProfile(
                sample_id=int(entry["sample_figure_3"]),
                approx_mmol_l=conc,
                near_axis=tuple(entry.get("near_axis", ())),
            )
        )
    if not profiles:
        raise ValueError(f"{path}: figures_3_and_4a.profiles is empty.")

    return BileAcidPriors(
        path=path,
        traces=tuple(traces),
        alpha_ranges=alpha_ranges,
        fwhm_medians_hz=fwhm_medians_hz,
        profiles=tuple(profiles),
    )


def load_priors(path=None) -> BileAcidPriors:
    """Load and cache NH_biliares_JRES.json priors."""
    return _load_priors_cached(str(resolve_priors_path(path)))


def _log_uniform(rng, lo: float, hi: float, size=None):
    if lo == hi:
        return np.full(size, lo, dtype=float) if size is not None else float(lo)
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size))


def sample_positions_hz(cfg, rng, priors: BileAcidPriors) -> dict[str, float]:
    """Sample relative F2 centers (Hz) for all 6 species using hierarchical intrafamily priors."""
    m, sim = cfg.model, cfg.simulation
    complete = priors.complete_traces
    if complete and rng.random() < 0.65:
        trace = complete[int(rng.integers(len(complete)))]
    else:
        trace = priors.traces[int(rng.integers(len(priors.traces)))]

    alpha_bounds = {"taurine": (0.42, 0.80), "glycine": (0.35, 0.65)}
    raw_ppm: dict[str, float] = {}
    family_shifts = {}
    for fam in ("taurine", "glycine"):
        if sim.family_shift_ppm > 0:
            shift = float(
                np.clip(
                    rng.normal(0.0, sim.family_shift_ppm),
                    -3.0 * sim.family_shift_ppm,
                    3.0 * sim.family_shift_ppm,
                )
            )
        else:
            shift = 0.0
        family_shifts[fam] = shift

    for fam, members in FAMILIES.items():
        tpl = getattr(trace, fam)
        lo_a, hi_a = alpha_bounds[fam]
        if tpl.alpha is not None:
            alpha = tpl.alpha
        else:
            amin, amax, _ = priors.alpha_ranges[fam]
            alpha = float(rng.uniform(amin, amax))
        if sim.alpha_jitter > 0:
            alpha = float(np.clip(alpha + rng.normal(0.0, sim.alpha_jitter), lo_a, hi_a))
        else:
            alpha = float(np.clip(alpha, lo_a, hi_a))

        if sim.span_jitter_frac > 0:
            scale = float(np.clip(rng.normal(1.0, sim.span_jitter_frac), 0.70, 1.35))
        else:
            scale = 1.0
        span = tpl.span_ppm * scale
        mu = tpl.mu_ppm + family_shifts[fam]
        raw_ppm[members[0]] = mu
        raw_ppm[members[1]] = mu - alpha * span
        raw_ppm[members[2]] = mu - span

    # Prevent accidental family crossover while allowing realistic inter-family drift.
    min_inter_gap_ppm = 0.015
    if raw_ppm["TCDCA"] - raw_ppm["GCA"] < min_inter_gap_ppm:
        needed = 0.5 * (min_inter_gap_ppm - (raw_ppm["TCDCA"] - raw_ppm["GCA"]))
        for sp in TAURINE_SPECIES:
            raw_ppm[sp] += needed
        for sp in GLYCINE_SPECIES:
            raw_ppm[sp] -= needed

    # Tiny per-species jitter (~0.3 Hz at 600 MHz) without violating intrafamily order.
    if sim.span_jitter_frac > 0 or sim.alpha_jitter > 0:
        for members in FAMILIES.values():
            p1, p2, p3 = (raw_ppm[sp] + float(rng.normal(0.0, 0.0004)) for sp in members)
            ordered = sorted((p1, p2, p3), reverse=True)
            for sp, val in zip(members, ordered):
                raw_ppm[sp] = val

    nu_raw = {sp: (raw_ppm[sp] - sim.reference_ppm) * sim.field_mhz for sp in SPECIES_ORDER}
    min_nu = min(nu_raw.values())
    max_nu = max(nu_raw.values())
    lo_shift = -m.center_limit - min_nu
    hi_shift = m.center_limit - max_nu
    if sim.global_shift_ppm > 0:
        shift_hz = float(rng.uniform(-sim.global_shift_ppm, sim.global_shift_ppm) * sim.field_mhz)
    else:
        shift_hz = 0.0
    if lo_shift <= hi_shift:
        shift_hz = float(np.clip(shift_hz, lo_shift, hi_shift))
    else:
        shift_hz = 0.5 * (lo_shift + hi_shift)

    return {
        sp: float(np.clip(nu_raw[sp] + shift_hz, -m.center_limit, m.center_limit))
        for sp in SPECIES_ORDER
    }


def _weak_level(profile: ConcentrationProfile, sp: str, rng) -> float:
    fam_members = FAMILIES[SPECIES_TO_FAMILY[sp]]
    present_vals = [
        profile.approx_mmol_l[s] for s in fam_members if profile.approx_mmol_l[s] is not None
    ]
    base = min(present_vals) if present_vals else 3.0
    return float(base * rng.uniform(0.04, 0.18))


def _choose_species_and_concentrations(
    cfg, rng, priors: BileAcidPriors, stage: int, count: int | None, species: tuple[str, ...] | None
) -> tuple[tuple[str, ...], np.ndarray]:
    m, sim = cfg.model, cfg.simulation
    if species is not None:
        selected = tuple(species)
        for sp in selected:
            if sp not in SPECIES_TO_FAMILY:
                raise ValueError(f"Unknown bile-acid species: {sp}")
        if len(selected) > m.slots:
            raise ValueError("Requested species exceed configured slots.")
        matching = [
            p for p in priors.profiles if all(p.approx_mmol_l[sp] is not None for sp in selected)
        ]
        pool = matching if matching else list(priors.complete_profiles or priors.profiles)
        profile = pool[int(rng.integers(len(pool)))]
        concs = np.array(
            [
                profile.approx_mmol_l[sp]
                if profile.approx_mmol_l[sp] is not None
                else _weak_level(profile, sp, rng)
                for sp in selected
            ],
            dtype=float,
        )
        return selected, concs

    if count is None:
        if stage <= 3:
            if stage >= 2 and rng.random() < cfg.train.negative_fraction:
                return (), np.empty(0, dtype=float)
            profile = priors.profiles[int(rng.integers(len(priors.profiles)))]
            sp = profile.present[int(rng.integers(len(profile.present)))]
            return (sp,), np.array([profile.approx_mmol_l[sp]], dtype=float)

        if rng.random() < cfg.train.negative_fraction:
            return (), np.empty(0, dtype=float)

        draw = rng.random()
        if draw < 0.50:
            profile = priors.profiles[int(rng.integers(len(priors.profiles)))]
            chosen = []
            vals = []
            for sp in SPECIES_ORDER:
                v = profile.approx_mmol_l[sp]
                if v is not None:
                    chosen.append(sp)
                    vals.append(v)
                elif rng.random() < sim.weak_missing_prob:
                    chosen.append(sp)
                    vals.append(_weak_level(profile, sp, rng))
        elif draw < 0.80 and priors.complete_profiles:
            profile = priors.complete_profiles[int(rng.integers(len(priors.complete_profiles)))]
            chosen = list(SPECIES_ORDER)
            vals = [profile.approx_mmol_l[sp] for sp in chosen]
        else:
            profile = priors.profiles[int(rng.integers(len(priors.profiles)))]
            avail = list(profile.present)
            k = int(rng.integers(1, min(len(avail), m.slots) + 1))
            idx = sorted(rng.choice(len(avail), size=k, replace=False).tolist())
            chosen = [avail[i] for i in idx]
            vals = [profile.approx_mmol_l[sp] for sp in chosen]

        if len(chosen) > m.slots:
            idx = sorted(rng.choice(len(chosen), size=m.slots, replace=False).tolist())
            chosen = [chosen[i] for i in idx]
            vals = [vals[i] for i in idx]
        return tuple(chosen), np.array(vals, dtype=float)

    if not 0 <= count <= m.slots:
        raise ValueError("Count must fit the configured slots.")
    if count == 0:
        return (), np.empty(0, dtype=float)
    if count == 6:
        if priors.complete_profiles and rng.random() < 0.80:
            profile = priors.complete_profiles[int(rng.integers(len(priors.complete_profiles)))]
            return SPECIES_ORDER, np.array(
                [profile.approx_mmol_l[sp] for sp in SPECIES_ORDER], dtype=float
            )
        profile = priors.profiles[int(rng.integers(len(priors.profiles)))]
        concs = np.array(
            [
                profile.approx_mmol_l[sp]
                if profile.approx_mmol_l[sp] is not None
                else _weak_level(profile, sp, rng)
                for sp in SPECIES_ORDER
            ],
            dtype=float,
        )
        return SPECIES_ORDER, concs

    if count == 4 and priors.four_species_profiles and rng.random() < 0.80:
        profile = priors.four_species_profiles[int(rng.integers(len(priors.four_species_profiles)))]
        selected = profile.present
        return selected, np.array([profile.approx_mmol_l[sp] for sp in selected], dtype=float)

    if count == 2 and rng.random() < 0.25 and priors.complete_profiles:
        profile = priors.complete_profiles[int(rng.integers(len(priors.complete_profiles)))]
        selected = ("TDCA", "TCDCA")
        return selected, np.array([profile.approx_mmol_l[sp] for sp in selected], dtype=float)

    eligible = [p for p in priors.profiles if len(p.present) >= count]
    pool = eligible if eligible else list(priors.complete_profiles or priors.profiles)
    profile = pool[int(rng.integers(len(pool)))]
    avail = list(profile.present)
    idx = sorted(rng.choice(len(avail), size=count, replace=False).tolist())
    selected = tuple(avail[i] for i in idx)
    return selected, np.array([profile.approx_mmol_l[sp] for sp in selected], dtype=float)


def simulate_bile_acids(
    cfg,
    rng,
    stage=5,
    *,
    count=None,
    with_singlet=None,
    priors: BileAcidPriors | None = None,
    species: tuple[str, ...] | None = None,
    linewidth_regime: str = "mixed",
    snr: float | None = None,
    j_std_hz: float | None = None,
    gamma_jitter_log_std: float | None = None,
):
    """Generate one hierarchical synthetic ROI for 0..6 conjugated bile-acid NH triplets."""
    from .data import Sample

    if linewidth_regime not in ("mixed", "narrow", "broad"):
        raise ValueError("linewidth_regime must be 'mixed', 'narrow', or 'broad'.")

    g, m, sim = cfg.grid, cfg.model, cfg.simulation
    t, f = g.axes()
    if priors is None:
        priors = load_priors(sim.priors_path or None)

    selected, concs = _choose_species_and_concentrations(cfg, rng, priors, stage, count, species)
    n = len(selected)

    if with_singlet is None:
        with_singlet = stage >= 3 and (rng.random() < 0.65 or n == 0)

    is_broad = (
        True
        if linewidth_regime == "broad"
        else False
        if linewidth_regime == "narrow"
        else bool(rng.random() < sim.broad_fraction)
    )

    labels = np.empty((n, 4), dtype=float)
    coeff = np.empty(n, dtype=complex)
    amplitudes = np.empty(n, dtype=float)

    if n:
        positions = sample_positions_hz(cfg, rng, priors)
        j_sigma = sim.family_j_std_hz if j_std_hz is None else float(j_std_hz)
        # Occasionally broaden intra-family J dispersion so the network does not assume equal J.
        if j_std_hz is None and stage >= 4 and rng.random() < 0.20:
            j_sigma = max(j_sigma, 1.0)

        fam_j = {
            fam: float(rng.uniform(m.j_min, m.j_max)) for fam in ("taurine", "glycine")
        }
        fam_log_r = {
            fam: float(rng.uniform(np.log(m.rate_min), np.log(m.rate_max)))
            for fam in ("taurine", "glycine")
        }
        narrow_hi = min(2.0, m.gamma_max)
        fam_narrow_gamma = {
            fam: float(_log_uniform(rng, m.gamma_min, narrow_hi))
            for fam in ("taurine", "glycine")
        }
        broad_scale = float(rng.uniform(0.50, 1.05))
        g_log_std = (
            (0.15 if is_broad else 0.18)
            if gamma_jitter_log_std is None
            else float(gamma_jitter_log_std)
        )
        fam_resp = {
            fam: float(np.exp(rng.normal(0.0, 0.5 * sim.response_jitter_log_std)))
            if sim.response_jitter_log_std > 0
            else 1.0
            for fam in ("taurine", "glycine")
        }

        for i, sp in enumerate(selected):
            fam = SPECIES_TO_FAMILY[sp]
            nu = positions[sp]
            j_val = float(
                np.clip(
                    fam_j[fam] + (rng.normal(0.0, j_sigma) if j_sigma > 0 else 0.0),
                    m.j_min,
                    m.j_max,
                )
            )
            if is_broad:
                base_gamma = 0.5 * priors.fwhm_medians_hz[sp] * broad_scale
            else:
                base_gamma = fam_narrow_gamma[fam]
            gamma_val = float(
                np.clip(
                    base_gamma * (np.exp(rng.normal(0.0, g_log_std)) if g_log_std > 0 else 1.0),
                    m.gamma_min,
                    m.gamma_max,
                )
            )
            r_val = float(
                np.clip(
                    np.exp(
                        fam_log_r[fam]
                        + (
                            rng.normal(0.0, sim.family_r_log_std)
                            if sim.family_r_log_std > 0
                            else 0.0
                        )
                    ),
                    m.rate_min,
                    m.rate_max,
                )
            )
            labels[i] = (nu, j_val, gamma_val, r_val)
            jitter = (
                float(np.exp(rng.normal(0.0, sim.response_jitter_log_std)))
                if sim.response_jitter_log_std > 0
                else 1.0
            )
            amplitudes[i] = concs[i] * fam_resp[fam] * jitter

        target_median = float(_log_uniform(rng, 0.4, 1.5))
        amplitudes = amplitudes * (target_median / max(float(np.median(amplitudes)), 1e-12))

        if stage == 1:
            phases = np.zeros(n, dtype=float)
        elif rng.random() < 0.75:
            phi0 = float(rng.uniform(-np.pi, np.pi))
            phi1 = float(rng.normal(0.0, 0.25))
            phases = phi0 + phi1 * (labels[:, 0] / m.center_limit) + rng.normal(0.0, 0.1, n)
        else:
            phases = rng.uniform(-np.pi, np.pi, n)
        coeff = amplitudes * np.exp(1j * phases)

    signal = np.zeros((g.echoes, g.points), dtype=complex)
    if n:
        signal += (coeff[:, None, None] * basis(labels, t, f, g.sign)).sum(0)

    singlets = np.empty((0, 3), dtype=float)
    if with_singlet:
        if n:
            anchor = labels[int(rng.integers(n)), 0]
            offset = float(rng.choice([-1, 1]) * rng.uniform(1.0, 10.0))
            position = float(np.clip(anchor + offset, -m.center_limit, m.center_limit))
            amp_scale = float(np.median(amplitudes))
        else:
            position = float(rng.uniform(-m.center_limit, m.center_limit))
            amp_scale = 1.0
        if is_broad:
            broad_lo = min(max(m.gamma_min, 1.5), m.gamma_max)
            width = float(_log_uniform(rng, broad_lo, m.gamma_max))
        else:
            width = float(_log_uniform(rng, m.gamma_min, min(2.5, m.gamma_max)))
        rate = float(_log_uniform(rng, m.rate_min, m.rate_max))
        singlets = np.array([[position, width, rate]], dtype=float)
        strength = (
            amp_scale * float(rng.uniform(0.25, 3.0)) * np.exp(1j * float(rng.uniform(-np.pi, np.pi)))
        )
        signal += strength * basis([position, 0.0, width, rate], t, f, g.sign, singlet=True)

    from .data import Sample, add_experimental_artifacts

    height = float(np.median(amplitudes / (4.0 * labels[:, 2]))) if n else 0.3
    signal = add_experimental_artifacts(signal, cfg, rng, stage, ref_height=height)
    if snr is None:
        effective_snr = 100.0 if stage == 1 else float(_log_uniform(rng, 1.0 if stage == 5 else 3.0, 60.0))
    else:
        effective_snr = float(snr)
    if np.isfinite(effective_snr) and effective_snr > 0:
        noise = rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)
        signal += noise * (height / effective_snr)

    origin_hz = float(sim.reference_ppm * sim.field_mhz)
    return Sample(
        signal,
        labels,
        singlets,
        origin=origin_hz,
        coefficients=coeff,
        species=selected,
    )
