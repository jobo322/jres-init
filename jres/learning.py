"""Permutation-invariant supervision of triplets and their reconstruction."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from .physics import reconstruction_loss


def assign(predicted, labels):
    """Match by location and coupling, independent of order. R=0 means padding."""
    if labels.shape[1] == 1:
        return labels
    estimates = predicted.detach().cpu().numpy()
    truth = labels.detach().cpu().numpy()
    aligned = np.zeros_like(truth)
    for i, row in enumerate(truth):
        active = row[row[:, 3] > 0]
        if len(active):
            distance = np.abs(estimates[i, :, None, :2] - active[None, :, :2]).sum(2)
            dst, src = linear_sum_assignment(distance)
            aligned[i, dst] = active[src]
    return torch.from_numpy(aligned).to(predicted.device)


def heat_loss(logits, labels, bank):
    # Supervise the whole map, including peaks missed by non-maximum suppression.
    nu = labels[..., 0, None, None]
    j = labels[..., 1, None, None]
    df = (bank.centers[1] - bank.centers[0]).abs()
    dj = bank.j[1] - bank.j[0]
    d2 = ((bank.centers - nu) / df).square() + ((bank.j[:, None] - j) / dj).square()
    targets = torch.softmax(-0.5 * d2.flatten(2), dim=2)
    log_p = torch.log_softmax(logits.flatten(1), dim=1)
    valid = labels[..., 3] > 0
    loss = -(targets * log_p[:, None]).sum(2)
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def objective(model, result, batch):
    x, labels, singlets = batch
    theta = result["theta"]
    truth = assign(theta, labels)
    active = truth[..., 3] > 0
    mask = active.float()
    count = mask.sum().clamp_min(1)
    errors = torch.cat(
        [
            (theta[..., :2] - truth[..., :2]) / 0.25,
            (theta[..., 2:].log() - truth[..., 2:].clamp_min(1e-6).log()) / 0.5,
        ],
        dim=2,
    )
    loss = F.smooth_l1_loss(errors, torch.zeros_like(errors), reduction="none")
    regression = (loss.mean(2) * mask).sum() / count
    classification = F.binary_cross_entropy_with_logits(result["presence"], mask)
    heat = heat_loss(result["heat"], labels, model.bank)
    total = regression + classification + 0.25 * heat
    weight = model.cfg.train.reconstruction_weight
    if weight:
        rec = reconstruction_loss(
            theta, active, x, model.bank.t, model.bank.f, model.cfg.grid.sign, singlets
        )
        total = total + weight * rec
    return total, truth


def metrics(result, truth):
    with torch.no_grad():
        active = truth[..., 3] > 0
        detected = result["presence"] >= 0
        delta = (result["theta"] - truth).abs()
        hits = active & detected & (delta[..., :2] <= 0.25).all(-1)
        errors = (delta * active[..., None]).sum((0, 1))
        return torch.stack([*errors, active.sum(), detected.sum(), hits.sum()])
