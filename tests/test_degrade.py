import numpy as np
from voiceslice.degrade import babble, far, reverb, white
from voiceslice.metrics import error_breakdown, risk_coverage


def test_white_shape():
    x = np.random.randn(8000).astype(np.float32)
    y = white(x, 10)
    assert y.shape == x.shape and y.dtype == np.float32


def test_reverb_decays():
    x = np.zeros(16000, dtype=np.float32); x[0] = 1.0
    y = reverb(x, rt60=0.5)
    early = np.abs(y[:800]).sum()
    late = np.abs(y[8000:16000]).sum()
    assert early > late


def test_babble_falls_back_without_others():
    x = np.ones(16000, dtype=np.float32)
    y = babble(x, [], 5)
    assert y.shape == x.shape


def test_far_is_finite():
    x = np.random.randn(16000).astype(np.float32)
    y = far(x, rt60=0.3, snr_db=5)
    assert np.isfinite(y).all()


def test_error_breakdown_counts():
    s, d, i, n = error_breakdown("a b c", "a x c")
    assert (s, d, i, n) == (1, 0, 0, 3)


def test_error_breakdown_deletion():
    s, d, i, n = error_breakdown("a b c", "a c")
    assert d == 1 and n == 3


def test_risk_coverage_shape():
    cov, risk, aurc = risk_coverage([0.1, 0.5, 0.9], [True, False, True])
    assert len(cov) == 3 and len(risk) == 3 and aurc >= 0
