"""除 WER 之外的指标：错误分解、风险-覆盖。"""
from __future__ import annotations
import numpy as np

from .wer import _lev


def error_breakdown(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """返回 (替换, 删除, 插入, 参考词数)。回溯编辑距离。"""
    a, b = ref.split(), hyp.split()
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (a[i-1] != b[j-1]))
    i, j, sub, dele, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (a[i-1] != b[j-1]):
            if a[i-1] != b[j-1]:
                sub += 1
            i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i-1][j] + 1:
            dele += 1; i -= 1
        else:
            ins += 1; j -= 1
    return sub, dele, ins, n


def risk_coverage(conf: list[float], correct: list[bool]):
    """按置信度从高到低保留，返回 (coverages, risks, AURC)。"""
    order = np.argsort(-np.asarray(conf))
    acc = np.asarray(correct, dtype=float)[order]
    cov = np.arange(1, len(acc) + 1) / len(acc)
    risk = 1.0 - np.cumsum(acc) / np.arange(1, len(acc) + 1)
    aurc = float(np.trapezoid(risk, cov))
    return cov.tolist(), risk.tolist(), aurc
