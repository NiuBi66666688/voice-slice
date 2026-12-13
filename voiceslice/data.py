"""读数据：支持 parquet（HF datasets 导出的 audio 结构）或文件夹里的音频。"""
from __future__ import annotations
import io
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np


def _read_parquet(path: str):
    import pandas as pd
    df = pd.read_parquet(path)
    for _, row in df.iterrows():
        a = row["audio"]
        b = a["bytes"] if isinstance(a, dict) else a
        yield b, str(row["text"])


def _read_folder(path: str):
    import soundfile as sf
    for f in sorted(Path(path).glob("*.wav")) + sorted(Path(path).glob("*.flac")):
        x, sr = sf.read(str(f), dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        txt = f.with_suffix(".txt")
        yield x, (txt.read_text(encoding="utf-8").strip() if txt.exists() else "")


def load_items(path: str) -> list[tuple[np.ndarray, str]]:
    import soundfile as sf
    p = Path(path)
    items = []
    if p.is_file():
        for b, text in _read_parquet(str(p)):
            x, sr = sf.read(io.BytesIO(b), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            items.append((x, text))
    elif p.is_dir():
        for x, text in _read_folder(str(p)):
            items.append((x, text))
    else:
        raise FileNotFoundError(path)
    return items
