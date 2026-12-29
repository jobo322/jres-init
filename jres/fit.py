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


def _group_index(groups, n, name):
    if groups is None:
        return np.arange(n, dtype=int), n
    arr = np.asarray(groups)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"{name} must be a 1D sequence of length {n}.")
    if n == 0:
        return np.empty(0, dtype=int), 0
    _, inverse = np.unique(arr, return_inverse=True)
    return inverse.astype(int), int(inverse.max()) + 1


def _triplet_basis_and_grads(theta, t, f, sign, *, need_grads=False):
    """Rank-3 separable triplet basis [n, M] and optional analytical derivatives."""
    n = len(theta)
    m_size = len(t) * len(f)
    if n == 0:
        empty = np.empty((0, m_size), dtype=np.complex128)
        return (empty, empty, empty, empty, empty) if need_grads else empty
    nu = theta[:, 0:1]
    j = theta[:, 1:2]
    w = theta[:, 2:3]
    r = theta[:, 3:4]
    decay = np.exp(-r * t[None, :])
    rot = np.exp((2j * np.pi * sign) * j * t[None, :])
    q0 = 1.0 / (w + 1j * (f[None, :] - nu))
    qp = 1.0 / (w + 1j * (f[None, :] - nu - j))
    qm = 1.0 / (w + 1j * (f[None, :] - nu + j))
    t_mat = np.stack((0.25 * decay * rot.conj(), 0.5 * decay, 0.25 * decay * rot), axis=-1)
    f_mat = np.stack((qm, q0, qp), axis=1)
    h_grid = t_mat @ f_mat
    h_flat = h_grid.reshape(n, m_size)
    if not need_grads:
        return h_flat
    f_dg = -np.stack((qm * qm, q0 * q0, qp * qp), axis=1)
    dg = (t_mat @ f_dg).reshape(n, m_size)
    dnu = -1j * dg
    t_dj_q = np.stack((-0.25j * decay * rot.conj(), 0.25j * decay * rot), axis=-1)
    f_dj_q = np.stack((qm * qm, qp * qp), axis=1)
    omega_t = (2.0 * np.pi * sign) * t[None, :]
    t_dj_t = np.stack(
        (-0.25j * omega_t * decay * rot.conj(), 0.25j * omega_t * decay * rot), axis=-1
    )
    f_dj_t = np.stack((qm, qp), axis=1)
    dj = (t_dj_q @ f_dj_q + t_dj_t @ f_dj_t).reshape(n, m_size)
    dr = ((-t[None, :, None]) * h_grid).reshape(n, m_size)
    return h_flat, dnu, dj, dg, dr


def _singlet_basis_and_grads(shapes, t, f, *, need_grads=False):
    """Rank-1 separable singlet basis [k, M] and optional analytical derivatives."""
    k = len(shapes)
    m_size = len(t) * len(f)
    if k == 0:
        empty = np.empty((0, m_size), dtype=np.complex128)
        return (empty, empty, empty, empty) if need_grads else empty
    nu = shapes[:, 0:1]
    w = shapes[:, 1:2]
    r = shapes[:, 2:3]
    decay = np.exp(-r * t[None, :])
    q0 = 1.0 / (w + 1j * (f[None, :] - nu))
    g_grid = decay[:, :, None] * q0[:, None, :]
    g_flat = g_grid.reshape(k, m_size)
    if not need_grads:
        return g_flat
    dg = (-g_grid * q0[:, None, :]).reshape(k, m_size)
    dnu = -1j * dg
    dr = ((-t[None, :, None]) * g_grid).reshape(k, m_size)
    return g_flat, dnu, dg, dr


def refine(
    signal,
    initial,
    cfg,
    singlets=None,
    *,
    max_nfev=80,
    vary_singlet=False,
    share_j=None,
    share_gamma=None,
):
    """Fit all triplets together. Singlet shapes are fixed unless vary_singlet.

    max_nfev=0 performs the linear solve only. Each complex coefficient
    encodes amplitude and phase in the original scale of the measurements.
    Optional share_j / share_gamma sequences tie J or HWHM across triplets
    sharing the same group label (for example, taurine vs. glycine families).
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

    j_inv, n_j = _group_index(share_j, n, "share_j")
    g_inv, n_g = _group_index(share_gamma, n, "share_gamma")
    n_triplet_params = n + n_j + n_g + n
    total_params = n_triplet_params + (3 if vary_singlet else 0)
    sign = cfg.grid.sign

    def unpack_theta(parameters):
        if n == 0:
            return np.empty((0, 4), dtype=float)
        nu = parameters[:n]
        j_vals = parameters[n : n + n_j][j_inv]
        g_vals = parameters[n + n_j : n + n_j + n_g][g_inv]
        rates = parameters[n + n_j + n_g : n_triplet_params]
        return np.column_stack((nu, j_vals, g_vals, rates))

    fixed_nuisance = _singlet_basis_and_grads(singlets, t, f, need_grads=False)

    def solve_coeffs(h_all):
        gram = h_all.conj() @ h_all.T
        rhs = h_all.conj() @ y
        try:
            coeff = np.linalg.solve(gram, rhs)
            if np.isfinite(coeff).all():
                return coeff, gram
        except np.linalg.LinAlgError:
            pass
        coeff = np.linalg.lstsq(h_all.T, y, rcond=None)[0]
        return coeff, None

    def objective(parameters):
        h_trip = _triplet_basis_and_grads(unpack_theta(parameters), t, f, sign, need_grads=False)
        extra = (
            _singlet_basis_and_grads(parameters[n_triplet_params:].reshape(1, 3), t, f)
            if vary_singlet
            else fixed_nuisance
        )
        h_all = np.vstack((h_trip, extra)) if len(extra) else h_trip
        coeff, _ = solve_coeffs(h_all)
        residual = (coeff @ h_all - y) / scale
        return np.concatenate((residual.real, residual.imag))

    def jacobian(parameters):
        h_trip, dnu, dj, dg, dr = _triplet_basis_and_grads(
            unpack_theta(parameters), t, f, sign, need_grads=True
        )
        if vary_singlet:
            extra, s_dnu, s_dg, s_dr = _singlet_basis_and_grads(
                parameters[n_triplet_params:].reshape(1, 3), t, f, need_grads=True
            )
            h_all = np.vstack((h_trip, extra)) if n else extra
        else:
            h_all = np.vstack((h_trip, fixed_nuisance)) if len(fixed_nuisance) else h_trip
        coeff, gram = solve_coeffs(h_all)
        r0 = coeff @ h_all - y
        k_total, m_size = h_all.shape
        u_mat = np.zeros((total_params, m_size), dtype=np.complex128)
        w_mat = np.zeros((k_total, total_params), dtype=np.complex128)
        for k in range(n):
            ck = coeff[k]
            col_nu = k
            u_mat[col_nu] += ck * dnu[k]
            w_mat[k, col_nu] += np.vdot(dnu[k], r0)
            col_j = n + j_inv[k]
            u_mat[col_j] += ck * dj[k]
            w_mat[k, col_j] += np.vdot(dj[k], r0)
            col_g = n + n_j + g_inv[k]
            u_mat[col_g] += ck * dg[k]
            w_mat[k, col_g] += np.vdot(dg[k], r0)
            col_r = n + n_j + n_g + k
            u_mat[col_r] += ck * dr[k]
            w_mat[k, col_r] += np.vdot(dr[k], r0)
        if vary_singlet:
            cs = coeff[n]
            for offset, deriv in enumerate((s_dnu[0], s_dg[0], s_dr[0])):
                col = n_triplet_params + offset
                u_mat[col] = cs * deriv
                w_mat[n, col] = np.vdot(deriv, r0)
        rhs_jac = h_all.conj() @ u_mat.T + w_mat
        if gram is not None:
            try:
                proj_coeff = np.linalg.solve(gram, rhs_jac)
            except np.linalg.LinAlgError:
                proj_coeff = np.linalg.lstsq(gram, rhs_jac, rcond=None)[0]
        else:
            proj_coeff = np.linalg.lstsq(h_all.conj() @ h_all.T, rhs_jac, rcond=None)[0]
        jac_complex = (u_mat.T - h_all.T @ proj_coeff) / scale
        return np.vstack((jac_complex.real, jac_complex.imag))

    def final_project(parameters):
        h_trip = _triplet_basis_and_grads(unpack_theta(parameters), t, f, sign, need_grads=False)
        extra = (
            _singlet_basis_and_grads(parameters[n_triplet_params:].reshape(1, 3), t, f)
            if vary_singlet
            else fixed_nuisance
        )
        design = (np.vstack((h_trip, extra)) if len(extra) else h_trip).T
        coeff, _, rank, singular = np.linalg.lstsq(design, y, rcond=None)
        residual = (design @ coeff - y) / scale
        return residual, coeff, rank, singular

    if n:
        j_start = np.array([np.median(initial[j_inv == k, 1]) for k in range(n_j)], dtype=float)
        g_clipped = np.clip(initial[:, 2], m.gamma_min, m.gamma_max)
        g_start = np.array(
            [np.exp(np.mean(np.log(g_clipped[g_inv == k]))) for k in range(n_g)], dtype=float
        )
        start = np.concatenate((initial[:, 0], j_start, g_start, initial[:, 3]))
        lo = np.concatenate(
            (
                np.full(n, -m.center_limit),
                np.full(n_j, m.j_min),
                np.full(n_g, m.gamma_min),
                np.full(n, m.rate_min),
            )
        )
        hi = np.concatenate(
            (
                np.full(n, m.center_limit),
                np.full(n_j, m.j_max),
                np.full(n_g, m.gamma_max),
                np.full(n, m.rate_max),
            )
        )
    else:
        start = np.empty(0, dtype=float)
        lo = np.empty(0, dtype=float)
        hi = np.empty(0, dtype=float)
    if vary_singlet:
        start = np.r_[start, singlets.ravel()]
        lo = np.r_[lo, f[0], m.gamma_min, m.rate_min]
        hi = np.r_[hi, f[-1], m.gamma_max, m.rate_max]
    if len(start) and max_nfev:
        fit = least_squares(
            objective,
            np.clip(start, lo, hi),
            jac=jacobian,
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
    residual, coeff, rank, singular = final_project(parameters)
    final = unpack_theta(parameters)
    shapes = parameters[n_triplet_params:].reshape(1, 3) if vary_singlet else singlets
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
