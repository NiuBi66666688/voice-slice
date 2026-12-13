import numpy as np
from voiceslice.noise import add_noise

def test_shapes_and_dtype():
    x = np.random.randn(16000).astype(np.float32)
    y = add_noise(x, 10)
    assert y.shape == x.shape and y.dtype == np.float32

def test_deterministic():
    x = np.ones(1000, dtype=np.float32)
    assert np.allclose(add_noise(x, 5, seed=7), add_noise(x, 5, seed=7))

def test_snr_roughly_right():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200000).astype(np.float32)
    y = add_noise(x, 10, seed=1)
    noise = y - x
    snr = 10 * np.log10((x**2).mean() / (noise**2).mean())
    assert 9.0 < snr < 11.0
