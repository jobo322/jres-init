"""Complex Lorentzian convention: 1/(gamma + i*(f-nu))."""

import numpy as np
import torch


def basis(theta, t, f, sign=1, *, singlet=False):
    """Complex NumPy basis (..., T, F). Input columns: center, |J|, HWHM, R."""
    nu, j, gamma, rate = np.moveaxis(np.asarray(theta, dtype=float), -1, 0)
    t = np.asarray(t, dtype=float)[:, None]
    f = np.asarray(f, dtype=float)[None, :]
    delta = f - nu[..., None, None]
    width = gamma[..., None, None]
    decay = np.exp(-rate[..., None, None] * t)
    central = 1 / (width + 1j * delta)
    if singlet:
        return decay * central
    shift = j[..., None, None]
    rotation = np.exp(2j * np.pi * sign * shift * t)
    upper = rotation / (width + 1j * (delta - shift))
    lower = rotation.conj() / (width + 1j * (delta + shift))
    return decay * (lower + 2 * central + upper) / 4


def torch_basis(theta, t, f, sign, *, singlet=False):
    """Differentiable real/imaginary pair, both [batch, slots, T, F]."""
    nu, j, gamma, rate = theta[..., None, None, :].unbind(-1)
    time = t[:, None]
    decay = torch.exp(-rate * time)
    delta = f - nu
    inverse = (gamma.square() + delta.square()).reciprocal()
    real, imag = gamma * inverse, -delta * inverse
    if singlet:
        return real * decay, imag * decay
    real, imag = real * 0.5, imag * 0.5
    angle = (2 * torch.pi * sign) * j * time
    cos, sin = torch.cos(angle), torch.sin(angle)
    for side in (-1, 1):
        distance = delta - side * j
        scale = 0.25 / (gamma.square() + distance.square())
        real = real + (gamma * cos + distance * side * sin) * scale
        imag = imag + (gamma * side * sin - distance * cos) * scale
    return real * decay, imag * decay


def reconstruction_loss(theta, active, x, t, f, sign, nuisance):
    """Project complex amplitudes out on the supervised active set.

    nuisance holds annotated singlets, padded with R=0. Their centers and
    widths are given only to this loss, never to the encoder.
    """
    real, imag = torch_basis(theta, t, f, sign)
    mask = active[:, :, None, None]
    real, imag = real * mask, imag * mask
    if nuisance.shape[1]:
        valid = nuisance[..., 2] > 0
        nu, gamma, rate = nuisance.unbind(-1)
        params = torch.stack([nu, torch.zeros_like(nu), gamma.clamp_min(1e-6), rate], -1)
        sr, si = torch_basis(params, t, f, sign, singlet=True)
        real = torch.cat([real, sr * valid[..., None, None]], 1)
        imag = torch.cat([imag, si * valid[..., None, None]], 1)
    real, imag = real.flatten(2), imag.flatten(2)
    norm = (real.square() + imag.square()).sum(2, keepdim=True).clamp_min(1e-12).sqrt()
    real, imag = real / norm, imag / norm
    # Each row is the response to the real or imaginary part of one coefficient.
    rows = torch.cat([torch.cat([real, imag], 2), torch.cat([-imag, real], 2)], 1)
    signal = x.flatten(1).unsqueeze(-1)
    gram = rows @ rows.transpose(1, 2)
    rhs = rows @ signal
    # Solve only a tiny real system on the CPU when running on Metal.
    target_device = "cpu" if x.device.type == "mps" else x.device
    ridge = 1e-5 * torch.eye(gram.size(-1), device=target_device, dtype=gram.dtype)
    coeff = torch.linalg.solve(gram.to(target_device) + ridge, rhs.to(target_device)).to(x.device)
    error = signal - rows.transpose(1, 2) @ coeff
    relative = error.square().sum((1, 2)) / signal.square().sum((1, 2)).clamp_min(1e-12)
    keep = active.any(1).float()
    return (relative * keep).sum() / keep.sum().clamp_min(1)
