"""词错误率与置信区间。不依赖 jiwer。"""
from __future__ import annotations
import random
from typing import Iterable, Sequence


def _lev(a: Sequence[str], b: Sequence[str]) -> int:
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    return _lev(r, h) / max(1, len(r))


def corpus_wer(refs: Iterable[str], hyps: Iterable[str]) -> float:
    num, den = 0, 0
    for r, h in zip(refs, hyps):
        rs, hs = r.split(), h.split()
        num += _lev(rs, hs)
        den += max(1, len(rs))
    return num / den


def bootstrap_ci(refs, hyps, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """句级 bootstrap：返回 (low, high)。"""
    idx = list(range(len(refs)))
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        pick = [rng.choice(idx) for _ in idx]
        vals.append(corpus_wer([refs[i] for i in pick], [hyps[i] for i in pick]))
    vals.sort()
    lo = vals[int(alpha / 2 * n_boot)]
    hi = vals[int((1 - alpha / 2) * n_boot) - 1]
    return lo, hi
