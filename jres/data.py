"""The NPZ interface uses absolute Hz. All internal centers are relative to the ROI."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .physics import basis


@dataclass
class Sample:
    signal: np.ndarray
    labels: np.ndarray  # [n,4]: nu, J, gamma, R
    singlets: np.ndarray  # [k,3]: nu, gamma, R
    origin: float = 0.0
    coefficients: np.ndarray | None = None
    species: tuple[str, ...] | None = None


def add_experimental_artifacts(signal, cfg, rng, stage, *, ref_height):
    """Add optional F1=0 water-truncation sinc ripple and slow residual complex baseline."""
    sim = cfg.simulation
    if stage < 3 or (sim.sinc_ripple_prob <= 0 and sim.residual_baseline_prob <= 0):
        return signal
    t, f = cfg.grid.axes()
    fn = f / max(float(np.max(np.abs(f))), 1.0)
    if sim.sinc_ripple_prob > 0 and rng.random() < sim.sinc_ripple_prob:
        aq = sim.aq_s * float(rng.uniform(0.95, 1.05))
        r_water = float(np.exp(rng.uniform(np.log(0.3), np.log(3.5))))
        # Truncated off-resonance water FID creates a complex F1=0 comb with period 1/AQ.
        amp = ref_height * float(np.exp(rng.uniform(np.log(0.03), np.log(0.35))))
        phase = float(rng.uniform(-np.pi, np.pi))
        slope = 1.0 + float(rng.uniform(-0.25, 0.25)) * fn
        ripple = (
            amp
            * np.exp(1j * phase)
            * np.exp(-r_water * t)[:, None]
            * (slope * np.exp(-2j * np.pi * f * aq))[None, :]
        )
        signal = signal + ripple
    if sim.residual_baseline_prob > 0 and rng.random() < sim.residual_baseline_prob:
        r_bg = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        amp = ref_height * float(np.exp(rng.uniform(np.log(0.02), np.log(0.25))))
        coeffs = (rng.normal(size=3) + 1j * rng.normal(size=3)) * np.array([1.0, 0.6, 0.4])
        poly = coeffs[0] + coeffs[1] * fn + coeffs[2] * (fn**2)
        poly /= max(float(np.max(np.abs(poly))), 1e-12)
        signal = signal + amp * np.exp(-r_bg * t)[:, None] * poly[None, :]
    return signal


def simulate_generic(cfg, rng, stage=5, *, count=None, with_singlet=None):
    """Generate one generic random synthetic ROI across stages 1..5."""
    g, m = cfg.grid, cfg.model
    t, f = g.axes()
    if count is None:
        count = 1
        if stage >= 4:
            count = rng.integers(1, m.slots + 1)
        if stage >= 2 and rng.random() < cfg.train.negative_fraction:
            count = 0
    if not 0 <= count <= m.slots:
        raise ValueError("Count must fit the configured slots.")
    if with_singlet is None:
        with_singlet = stage >= 3 and (rng.random() < 0.65 or count == 0)

    def log_uniform(lo, hi, n):
        return np.exp(rng.uniform(np.log(lo), np.log(hi), n))

    labels = np.empty((count, 4))
    labels[:, 0] = rng.uniform(-m.center_limit, m.center_limit, count)
    labels[:, 1] = rng.uniform(m.j_min, m.j_max, count)
    labels[:, 2] = log_uniform(m.gamma_min, m.gamma_max, count)
    labels[:, 3] = log_uniform(m.rate_min, m.rate_max, count)
    if count > 1 and stage >= 5 and rng.random() < 0.6:
        # Include partially overlapped pairs, in addition to random overlaps.
        labels[1, 0] = np.clip(labels[0, 0] + rng.normal(0, 1.5), -m.center_limit, m.center_limit)
    amplitudes = log_uniform(0.3, 2.0, count)
    phases = rng.uniform(-np.pi, np.pi, count) if stage >= 2 else np.zeros(count)
    coeff = amplitudes * np.exp(1j * phases)
    signal = np.zeros((g.echoes, g.points), dtype=complex)
    if count:
        signal += (coeff[:, None, None] * basis(labels, t, f, g.sign)).sum(0)
    singlets = np.empty((0, 3))
    if with_singlet:
        offset = rng.choice([-1, 1]) * rng.uniform(0.6, 5)
        position = labels[0, 0] + offset if count else rng.uniform(-m.center_limit, m.center_limit)
        width = rng.uniform(m.gamma_min, m.gamma_max)
        rate = rng.uniform(m.rate_min, m.rate_max)
        singlets = np.array([[position, width, rate]])
        strength = rng.uniform(0.25, 3) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        signal += strength * basis([position, 0, width, rate], t, f, g.sign, singlet=True)
    # Typical unattenuated outer-line height / standard deviation per quadrature.
    height = np.median(amplitudes / (4 * labels[:, 2])) if count else 0.3
    signal = add_experimental_artifacts(signal, cfg, rng, stage, ref_height=float(height))
    snr = 100.0 if stage == 1 else log_uniform(1.0 if stage == 5 else 3.0, 60, 1)[0]
    noise = rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)
    signal += noise * (height / snr)
    return Sample(signal, labels, singlets, coefficients=coeff)


def simulate(cfg, rng, stage=5, *, count=None, with_singlet=None, priors=None):
    """Generate one synthetic ROI using either the generic or hierarchical bile-acid model."""
    if cfg.simulation.mode == "bile_acids":
        if rng.random() < cfg.simulation.generic_fraction:
            sample = simulate_generic(cfg, rng, stage, count=count, with_singlet=with_singlet)
            sample.origin = float(cfg.simulation.reference_ppm * cfg.simulation.field_mhz)
            return sample
        from .bile_acids import simulate_bile_acids

        return simulate_bile_acids(
            cfg, rng, stage, count=count, with_singlet=with_singlet, priors=priors
        )
    return simulate_generic(cfg, rng, stage, count=count, with_singlet=with_singlet)


def write_sample(path, sample, cfg):
    t, f = cfg.grid.axes()
    labels, singlets = sample.labels.copy(), sample.singlets.copy()
    labels[:, 0] += sample.origin
    singlets[:, 0] += sample.origin
    values = {
        "signal": sample.signal,
        "t1_s": t,
        "f2_hz": f + sample.origin,
        "origin_hz": sample.origin,
        "labels": labels,
        "singlets": singlets,
    }
    if sample.coefficients is not None:
        values["coefficients"] = sample.coefficients
    np.savez_compressed(path, **values)


def read_sample(path, cfg, *, supervised=False):
    """Never pass truth labels or coefficients to the inference pipeline."""
    expected_t, expected_f = cfg.grid.axes()
    with np.load(path, allow_pickle=False) as data:
        y, t, f = data["signal"], data["t1_s"], data["f2_hz"]
        if not np.iscomplexobj(y) or y.shape != (len(expected_t), len(expected_f)):
            raise ValueError(f"{path}: expected complex signal[T,F] matching config.toml.")
        if t.shape != expected_t.shape or f.shape != expected_f.shape:
            raise ValueError(f"{path}: axes must be 1D and match signal shape.")
        if f[1] < f[0]:
            f, y = f[::-1], y[:, ::-1]
        origin = float(data.get("origin_hz", f[len(f) // 2]))
        if not np.isfinite(origin) or not np.allclose(t, expected_t, atol=1e-7, rtol=1e-6):
            raise ValueError(f"{path}: invalid origin or t1_s inconsistent with acquisition grid.")
        if not np.allclose(f - origin, expected_f, atol=1e-5, rtol=1e-6):
            raise ValueError(f"{path}: f2_hz spacing/origin differs from the checkpoint grid.")
        if not np.isfinite(y).all() or not np.any(y):
            raise ValueError(f"{path}: invalid or empty signal.")
        singlets = np.array(data.get("singlets", np.empty((0, 3))), dtype=float)
        if (
            singlets.ndim != 2
            or singlets.shape[1] != 3
            or not np.isfinite(singlets).all()
            or (singlets[:, 1:] <= 0).any()
        ):
            raise ValueError(f"{path}: expected singlets[N,3] with positive HWHM and R.")
        singlets[:, 0] -= origin
        labels = np.empty((0, 4))
        if supervised:
            labels = np.array(data["labels"], dtype=float)
            m = cfg.model
            if labels.ndim != 2 or labels.shape[1] != 4 or len(labels) > m.slots:
                raise ValueError(f"{path}: expected labels[N,4], N <= slots.")
            labels[:, 0] -= origin
            lo = [-m.center_limit, m.j_min, m.gamma_min, m.rate_min]
            hi = [m.center_limit, m.j_max, m.gamma_max, m.rate_max]
            if not np.isfinite(labels).all() or (labels < lo).any() or (labels > hi).any():
                raise ValueError(f"{path}: labels outside the model bounds.")
    return Sample(np.ascontiguousarray(y), labels, singlets, origin)


def channels(y):
    normalized = y / np.abs(y).max()
    return np.stack((normalized.real, normalized.imag)).astype(np.float32)


def make_batch(samples, cfg, device):
    size = len(samples)
    labels = np.zeros((size, cfg.model.slots, 4), dtype=np.float32)
    singlets = np.zeros((size, max(len(s.singlets) for s in samples), 3), dtype=np.float32)
    for i, sample in enumerate(samples):
        labels[i, : len(sample.labels)] = sample.labels
        singlets[i, : len(sample.singlets)] = sample.singlets
    x = np.stack([channels(s.signal) for s in samples])
    return tuple(torch.from_numpy(a).to(device) for a in (x, labels, singlets))


def batch_stream(cfg, stage, seed, steps, device, folder=None):
    rng = np.random.default_rng(seed)
    files = sorted(Path(folder).glob("*.npz")) if folder else []
    if folder and not files:
        raise ValueError(f"No .npz files in {folder}")
    if folder and stage is None:
        for offset in range(0, len(files), cfg.train.batch):
            paths = files[offset : offset + cfg.train.batch]
            yield make_batch([read_sample(p, cfg, supervised=True) for p in paths], cfg, device)
        return
    priors = None
    if not files and cfg.simulation.mode == "bile_acids":
        from .bile_acids import load_priors

        priors = load_priors(cfg.simulation.priors_path or None)
    for _ in range(steps):
        if files:
            samples = [
                read_sample(files[i], cfg, supervised=True)
                for i in rng.integers(len(files), size=cfg.train.batch)
            ]
        else:
            samples = [simulate(cfg, rng, stage, priors=priors) for _ in range(cfg.train.batch)]
        yield make_batch(samples, cfg, device)
