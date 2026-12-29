"""Bounded variable projection on original, unnormalized complex measurements."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .physics import basis


@dataclass
class Fit:
    theta: np.ndarray
    coefficients: np.ndarray
    nuisance_shapes: np.ndarray
    nuisance_coefficients: np.ndarray
    relative_residual: float
    condition: float
    rank: int
    success: bool
    nfev: int
    message: str


def estimate_singlet(signal, theta, cfg):
    """Locate one nonoscillating line in the residual, without annotations."""
    t, f = cfg.grid.axes()
    m = cfg.model
    residual = np.array(signal, dtype=complex, copy=True)
    if len(theta):
        templates = basis(theta, t, f, cfg.grid.sign)
        design = templates.reshape(len(theta), -1).T
        coeff = np.linalg.lstsq(design, signal.ravel(), rcond=None)[0]
        residual -= (design @ coeff).reshape(residual.shape)
    trace = np.exp(-m.filter_rate * t) @ residual
    library = 1 / (m.filter_gamma + 1j * (f[None, :] - f[:, None]))
    score = np.abs(library.conj() @ trace) / np.linalg.norm(library, axis=1)
    return np.array([[f[score.argmax()], m.filter_gamma, m.filter_rate]])


def refine(signal, initial, cfg, singlets=None, *, max_nfev=80, vary_singlet=False):
    """Fit all triplets together. Singlet shapes are fixed unless vary_singlet.

    max_nfev=0 performs the linear solve only. Each complex coefficient
    encodes amplitude and phase in the original scale of the measurements.
    """
    t, f = cfg.grid.axes()
    m = cfg.model
    initial = np.asarray(initial, dtype=float).reshape(-1, 4)
    singlets = np.empty((0, 3)) if singlets is None else np.asarray(singlets).reshape(-1, 3)
    y = np.asarray(signal, dtype=np.complex128).ravel()
    scale = np.linalg.norm(y)
    if not np.isfinite(scale) or scale == 0 or signal.shape != (len(t), len(f)):
        raise ValueError("Invalid input for variable projection.")
    if max_nfev < 0:
        raise ValueError("max_nfev must be nonnegative.")
    n = len(initial)
    if not n and not len(singlets):
        return Fit(
            initial,
            np.empty(0, complex),
            singlets,
            np.empty(0, complex),
            1.0,
            1.0,
            0,
            True,
            0,
            "No candidates selected",
        )
    if vary_singlet and len(singlets) != 1:
        raise ValueError("Provide one initial singlet when refining its shape.")

    def make_singlets(shapes):
        nuisance = np.zeros((len(shapes), 4))
        nuisance[:, [0, 2, 3]] = shapes
        return basis(nuisance, t, f, cfg.grid.sign, singlet=True)

    nuisance_basis = make_singlets(singlets)

    def project(parameters):
        templates = basis(parameters[: 4 * n].reshape(n, 4), t, f, cfg.grid.sign)
        extra = make_singlets(parameters[4 * n :].reshape(1, 3)) if vary_singlet else nuisance_basis
        design = np.concatenate([templates, extra]).reshape(n + len(singlets), -1).T
        coeff, _, rank, singular = np.linalg.lstsq(design, y, rcond=None)
        residual = (design @ coeff - y) / scale
        return residual, coeff, rank, singular

    def objective(parameters):
        residual = project(parameters)[0]
        return np.concatenate((residual.real, residual.imag))

    start = initial.ravel()
    lo = np.tile([-m.center_limit, m.j_min, m.gamma_min, m.rate_min], n)
    hi = np.tile([m.center_limit, m.j_max, m.gamma_max, m.rate_max], n)
    if vary_singlet:
        start = np.r_[start, singlets.ravel()]
        lo = np.r_[lo, f[0], m.gamma_min, m.rate_min]
        hi = np.r_[hi, f[-1], m.gamma_max, m.rate_max]
    if len(start) and max_nfev:
        fit = least_squares(
            objective,
            np.clip(start, lo, hi),
            bounds=(lo, hi),
            method="trf",
            x_scale="jac",
            max_nfev=max_nfev,
        )
        parameters = fit.x
        success, nfev, message = fit.success, fit.nfev, fit.message
    else:
        parameters = start
        success, nfev, message = True, 0, "Linear projection only"
    residual, coeff, rank, singular = project(parameters)
    final = parameters[: 4 * n].reshape(n, 4)
    shapes = parameters[4 * n :].reshape(1, 3) if vary_singlet else singlets
    condition = singular[0] / singular[-1] if singular[-1] > 0 else np.inf
    if rank < len(coeff):
        success = False
        message = "Rank deficient: complex coefficients cannot be separated uniquely"
    return Fit(
        final,
        coeff[:n],
        shapes,
        coeff[n:],
        float(np.linalg.norm(residual)),
        float(condition),
        int(rank),
        bool(success),
        int(nfev),
        message,
    )
