"""向后兼容：老的 add_noise 仍可用。"""
from __future__ import annotations
import numpy as np

from .degrade import white


def add_noise(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    return white(x, snr_db, seed)
