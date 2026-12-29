"""Portable runtime and checkpoint handling."""

import os
from pathlib import Path

import torch

from .config import Config
from .model import Initializer


def select_device(request):
    if request != "auto":
        return torch.device(request)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path, state):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def load_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(state["config"])
    model = Initializer(cfg)
    model.load_state_dict(state["model"])
    return model.to(device).eval()
