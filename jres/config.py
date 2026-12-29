"""Acquisition axes and physical search bounds."""

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Grid:
    echoes: int
    dt_s: float
    first_s: float
    points: int
    df_hz: float
    sign: int

    def axes(self):
        t = self.first_s + np.arange(self.echoes) * self.dt_s
        f = (np.arange(self.points) - self.points // 2) * self.df_hz
        return t, f


@dataclass(frozen=True)
class Model:
    slots: int
    center_limit: float
    j_min: float
    j_max: float
    j_step: float
    gamma_min: float
    gamma_max: float
    rate_min: float
    rate_max: float
    filter_gamma: float
    filter_rate: float
    nms_center: float
    nms_j: float

    def couplings(self):
        count = round((self.j_max - self.j_min) / self.j_step)
        return np.linspace(self.j_min, self.j_max, count + 1)


@dataclass(frozen=True)
class Train:
    seed: int
    batch: int
    steps: int
    validation_steps: int
    epochs: int
    learning_rate: float
    reconstruction_weight: float
    negative_fraction: float


@dataclass(frozen=True)
class Config:
    grid: Grid
    model: Model
    train: Train

    @classmethod
    def from_dict(cls, values):
        cfg = cls(Grid(**values["grid"]), Model(**values["model"]), Train(**values["train"]))
        cfg.check()
        return cfg

    @classmethod
    def load(cls, path="config.toml"):
        return cls.from_dict(tomllib.loads(Path(path).read_text(encoding="utf-8")))

    def as_dict(self):
        return asdict(self)

    def check(self):
        g, m, h = self.grid, self.model, self.train
        if not all(np.isfinite(v) for group in self.as_dict().values() for v in group.values()):
            raise ValueError("Configuration must contain finite numbers.")
        if g.echoes < 8 or g.points < 16 or min(g.dt_s, g.df_hz) <= 0 or g.first_s < 0:
            raise ValueError("Check grid size, start time and increments.")
        if g.sign not in (-1, 1) or not 1 <= m.slots <= 6:
            raise ValueError("Use sign = ±1 and 1 to 6 slots.")
        if not (0 < m.gamma_min < m.gamma_max and 0 < m.rate_min < m.rate_max):
            raise ValueError("Invalid linewidth or decay bounds.")
        if not (0 < m.j_min < m.j_max < 0.5 / g.dt_s) or m.j_step <= 0:
            raise ValueError("Check J range and Nyquist limit in t1.")
        intervals = (m.j_max - m.j_min) / m.j_step
        if intervals < 1 or not np.isclose(intervals, round(intervals)):
            raise ValueError("J range must be a multiple of j_step.")
        if min(m.nms_center, m.nms_j, m.filter_gamma, m.filter_rate) <= 0:
            raise ValueError("The filter and suppression parameters must be positive.")
        if not g.df_hz <= m.center_limit < g.axes()[1][-1] - m.j_max:
            raise ValueError("Leave room for both outer lines within the F2 window.")
        if min(h.batch, h.steps, h.validation_steps, h.epochs, h.learning_rate) <= 0:
            raise ValueError("Check training settings.")
        if not 0 <= h.negative_fraction < 1 or h.reconstruction_weight < 0:
            raise ValueError("Invalid loss weight or probability.")
