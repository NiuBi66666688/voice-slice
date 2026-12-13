"""加噪：按信噪比注入白噪声，结果可复现。"""
from __future__ import annotations
import numpy as np


def add_noise(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """向 float32 波形注入高斯白噪声，使 SNR 约为 snr_db。"""
    x = np.asarray(x, dtype=np.float32)
    p = float((x ** 2).mean())
    if p <= 0:
        return x
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(x.shape).astype(np.float32)
    npow = float((n ** 2).mean())
    scale = float(np.sqrt(p / (10 ** (snr_db / 10.0)) / max(npow, 1e-12)))
    return (x + n * scale).astype(np.float32)
