"""Two-branch initializer for first-order triplets in hybrid JRES spectra."""

import numpy as np
import torch
from torch import nn


class FilterBank(nn.Module):
    """Fixed, separable matched filters, evaluated on the physical (J, center) grid."""

    def __init__(self, cfg):
        super().__init__()
        grid, model = cfg.grid, cfg.model
        t, f = grid.axes()
        j = model.couplings()
        indices = np.flatnonzero(np.abs(f) <= model.center_limit)
        centers = f[indices]
        # Fractional indices support J grids that differ from the F2 spacing.
        left = indices[None, :] - j[:, None] / grid.df_hz
        right = indices[None, :] + j[:, None] / grid.df_hz
        u = np.exp(-model.filter_rate * t)
        u /= np.linalg.norm(u)
        frequencies = np.r_[0, -j, j]
        time = np.exp(-2j * np.pi * grid.sign * frequencies[:, None] * t) * u
        projected = time[1:] - (time[1:] @ u)[:, None] * u
        projected /= np.linalg.norm(projected, axis=1, keepdims=True).clip(1e-12)
        time = np.concatenate((time, projected))
        spec = 1 / (model.filter_gamma - 1j * (f[:, None] - f[None, :]))
        spec /= np.linalg.norm(spec, axis=0)
        for name, array in {
            "u": u,
            "time_re": time.real,
            "time_im": time.imag,
            "spec_re": spec.real,
            "spec_im": spec.imag,
            "centers": centers,
            "j": j,
            "t": t,
            "f": f,
        }.items():
            self.register_buffer(name, torch.tensor(array, dtype=torch.float32), persistent=False)
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long), persistent=False)
        for name, pos in (("left", left), ("right", right)):
            base = np.floor(pos).astype(int)
            self.register_buffer(name, torch.tensor(base, dtype=torch.long), persistent=False)
            self.register_buffer(
                name + "_frac", torch.tensor(pos - base, dtype=torch.float32), persistent=False
            )

    @staticmethod
    def sample(values, base, frac):
        # [..., J, F] -> [..., J, centers]
        idx = base.expand(*values.shape[:-2], -1, -1)
        return torch.lerp(values.gather(-1, idx), values.gather(-1, idx + 1), frac)

    def align(self, features):
        features = features.unsqueeze(2).expand(-1, -1, self.j.numel(), -1)
        return torch.cat(
            [
                features.index_select(-1, self.indices),
                self.sample(features, self.left, self.left_frac),
                self.sample(features, self.right, self.right_frac),
            ],
            dim=1,
        )

    def forward(self, x):
        u = self.u[:, None]
        projected = x - (x * u).sum(-2, keepdim=True) * u
        xr, xi = x.unbind(1)
        tr = self.time_re @ xr - self.time_im @ xi
        ti = self.time_im @ xr + self.time_re @ xi
        zr = tr @ self.spec_re - ti @ self.spec_im
        zi = tr @ self.spec_im + ti @ self.spec_re
        z = torch.stack((zr, zi), dim=1)
        center = z[:, :, :1].index_select(-1, self.indices)
        center = center.expand(-1, -1, len(self.j), -1)
        low, high, low_p, high_p = z[:, :, 1:].chunk(4, dim=2)
        low = self.sample(low, self.left, self.left_frac)
        high = self.sample(high, self.right, self.right_frac)
        low_p = self.sample(low_p, self.left, self.left_frac)
        high_p = self.sample(high_p, self.right, self.right_frac)

        def magnitude(a):
            return (a.square().sum(1) + 1e-12).sqrt()

        pair = magnitude(low_p + high_p)
        # A single intense line should not be enough to declare a triplet.
        balance = 2 * torch.minimum(magnitude(low_p), magnitude(high_p))
        score = (pair + balance) / 2
        maps = torch.stack(
            [
                magnitude(center),
                magnitude(low),
                magnitude(high),
                magnitude(low + 2 * center + high),
                magnitude(low_p),
                magnitude(high_p),
                pair,
                balance,
            ],
            1,
        )
        relative = score / score.amax((1, 2), keepdim=True).clamp_min(1e-6)
        return projected, torch.log1p(maps), relative


class Residual(nn.Module):
    def __init__(self, channels, kernel, dilation=1):
        super().__init__()
        padding = (dilation * (kernel[0] // 2), kernel[1] // 2)
        self.net = nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel, padding=padding, dilation=(dilation, 1), bias=False
            ),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.activation(x + self.net(x))


class Initializer(nn.Module):
    """Each query starts at a distinct proposal and attends to the joint feature map."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.bank = FilterBank(cfg)
        self.encoder = nn.Sequential(
            nn.Conv2d(5, 16, (1, 9), padding=(0, 4)),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            Residual(16, (1, 7)),
            nn.Conv2d(16, 32, (5, 1), stride=(2, 1), padding=(2, 0)),
            Residual(32, (5, 1), 1),
            Residual(32, (5, 1), 2),
            nn.Conv2d(32, 48, (3, 1), stride=(2, 1), padding=(1, 0)),
            Residual(48, (5, 1), 4),
            Residual(48, (5, 1), 8),
            Residual(48, (3, 5)),
            nn.Conv2d(48, 16, 1),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(16 * 3 + 8 + 3, 64, 1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            Residual(64, (3, 3)),
            Residual(64, (3, 3)),
            nn.Conv2d(64, 96, 1),
            Residual(96, (3, 3)),
        )
        self.heat = nn.Conv2d(96, 1, 1)
        self.queries = nn.Parameter(torch.randn(cfg.model.slots, 96) * 0.02)
        self.attention = nn.MultiheadAttention(96, 4, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(96), nn.Linear(96, 128), nn.SiLU(), nn.Linear(128, 5)
        )
        # Begin near physical estimates. The dense heat loss trains the selector.
        nn.init.zeros_(self.heat.weight)
        nn.init.zeros_(self.heat.bias)
        nn.init.normal_(self.head[-1].weight, std=0.003)
        nn.init.zeros_(self.head[-1].bias)

    def proposals(self, scores):
        m, bank = self.cfg.model, self.bank
        b = scores.shape[0]
        if m.slots == 1:
            return scores.flatten(1).argmax(1, keepdim=True)
        nc = bank.centers.numel()
        # Prefer distinct local maxima over shoulders of a dominant multiplet.
        pooled = nn.functional.max_pool2d(scores[:, None], 3, stride=1, padding=1)
        maxima = scores == pooled[:, 0]
        unused = torch.ones_like(scores, dtype=torch.bool)
        available = unused.clone()
        chosen = []
        for _ in range(m.slots):
            mask = torch.where(available.flatten(1).any(1)[:, None, None], available, unused)
            peaks = maxima & mask
            mask = torch.where(peaks.flatten(1).any(1)[:, None, None], peaks, mask)
            index = scores.masked_fill(~mask, -torch.inf).reshape(b, -1).argmax(1)
            chosen.append(index)
            nu = bank.centers[index % nc][:, None, None]
            j = bank.j[index // nc][:, None, None]
            near = ((bank.centers - nu).abs() < m.nms_center) & (
                (bank.j[:, None] - j).abs() < m.nms_j
            )
            available = available & ~near
            unused = unused.flatten(1).scatter(1, index[:, None], False).reshape_as(scores)
        return torch.stack(chosen, 1)

    def forward(self, x):
        """x is [B, 2, T, F] in ascending F2 order, with a common scale per sample."""
        bank, m = self.bank, self.cfg.model
        projected, maps, score = bank(x)
        time = (bank.t / bank.t[-1])[None, None, :, None].expand_as(x[:, :1])
        features = self.encoder(torch.cat((x, projected, time), 1)).mean(2)
        local = bank.align(features)
        nu_axis = (bank.centers / m.center_limit).expand_as(score)
        j_axis = (bank.j[:, None] / m.j_max).expand_as(score)
        position = torch.stack([nu_axis, j_axis, score], 1)
        fused = self.fusion(torch.cat([maps, local, position], 1))
        logits = self.heat(fused).squeeze(1) + 4 * score.clamp_min(1e-5).log()
        index = self.proposals(logits.detach())
        tokens = fused.flatten(2).transpose(1, 2)
        queries = tokens.gather(1, index.unsqueeze(-1).expand(-1, -1, tokens.size(2)))
        queries = queries + self.queries
        context, _ = self.attention(queries, tokens, tokens, need_weights=False)
        presence, dx, dj, width, rate = self.head(queries + context).unbind(-1)
        nu = bank.centers[index % bank.centers.numel()] + m.nms_center * dx.tanh()
        j = bank.j[index // bank.centers.numel()] + m.nms_j * dj.tanh()
        gamma = m.gamma_min * (m.gamma_max / m.gamma_min) ** width.sigmoid()
        decay = m.rate_min * (m.rate_max / m.rate_min) ** rate.sigmoid()
        theta = torch.stack(
            [
                nu.clamp(-m.center_limit, m.center_limit),
                j.clamp(m.j_min, m.j_max),
                gamma,
                decay,
            ],
            -1,
        )
        return {"theta": theta, "presence": presence, "heat": logits, "prior": score}
