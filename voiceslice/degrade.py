"""退化算子：白噪声、babble、混响、远场。

每个算子只吃波形，返回波形，方便替换和组合。
"""
from __future__ import annotations
import numpy as np


def _scale_to_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    px = float((x ** 2).mean())
    pn = float((noise ** 2).mean())
    if px <= 0 or pn <= 0:
        return x.copy()
    g = np.sqrt(px / (10 ** (snr_db / 10.0)) / pn)
    return (x + g * noise).astype(np.float32)


def white(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _scale_to_snr(x, rng.standard_normal(x.shape).astype(np.float32), snr_db)


def babble(x: np.ndarray, others: list[np.ndarray], snr_db: float, seed: int = 0) -> np.ndarray:
    """用数据集里其他人的语音叠成 babble 噪声。"""
    if not others:
        return white(x, snr_db, seed)
    rng = np.random.default_rng(seed)
    n = np.zeros_like(x)
    k = min(len(others), 6)
    picks = rng.choice(len(others), size=k, replace=len(others) < k)
    for idx in picks:
        y = np.asarray(others[int(idx)], dtype=np.float32)
        if len(y) < len(x):
            y = np.tile(y, int(np.ceil(len(x) / max(1, len(y)))))[: len(x)]
        start = int(rng.integers(0, max(1, len(y) - len(x) + 1)))
        n += y[start : start + len(x)]
    return _scale_to_snr(x, n / k, snr_db)


def reverb(x: np.ndarray, rt60: float = 0.5, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """合成指数衰减 RIR 做卷积。rt60 越大越“空”。"""
    rng = np.random.default_rng(seed)
    n = int(rt60 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    rir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * t / rt60)
    rir /= np.linalg.norm(rir) + 1e-12
    y = np.convolve(x, rir, mode="full")[: len(x)]
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def far(x: np.ndarray, rt60: float = 0.5, snr_db: float = 10.0, sr: int = 16000, seed: int = 0):
    """远场：先混响，再叠噪声。"""
    return white(reverb(x, rt60=rt60, sr=sr, seed=seed), snr_db, seed + 1)
