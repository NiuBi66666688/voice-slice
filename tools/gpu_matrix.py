"""DCU 版矩阵：读 npy + index.json，用 transformers Whisper 跑退化条件。

用法：python tools/gpu_matrix.py --root /public/home/w7w7wl/npy73 --out reports/gpu
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceslice.degrade import babble, far, reverb, white  # noqa: E402
from voiceslice.metrics import error_breakdown  # noqa: E402
from voiceslice.wer import corpus_wer, wer  # noqa: E402

COND = ["clean", "white@10", "white@5", "babble@5", "reverb@0.5", "far@0.5:10"]


def apply(cond: str, x, others, seed):
    if cond == "clean":
        return x
    name, _, arg = cond.partition("@")
    if name == "white":
        return white(x, float(arg), seed)
    if name == "babble":
        return babble(x, others, float(arg), seed)
    if name == "reverb":
        return reverb(x, rt60=float(arg), seed=seed)
    if name == "far":
        p = arg.split(":")
        return far(x, rt60=float(p[0]), snr_db=float(p[1]) if len(p) > 1 else 10.0, seed=seed)
    raise ValueError(cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", default="/public/home/w7w7wl/assets/whisper-small")
    ap.add_argument("--out", default="reports/gpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conds", default=",".join(COND))
    a = ap.parse_args()

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    root = Path(a.root)
    items = json.loads((root / "index.json").read_text(encoding="utf-8"))
    waves = [np.load(root / it["file"]).astype(np.float32) for it in items]
    texts = [it["text"].strip().lower() for it in items]
    print(f"items={len(items)}", flush=True)

    proc = WhisperProcessor.from_pretrained(a.model, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, local_files_only=True).to("cuda").eval()

    rows = []
    for cond in [c for c in a.conds.split(",") if c]:
        t0 = time.time()
        hyps = []
        for i in range(0, len(waves), a.batch):
            chunk = [apply(cond, waves[j], waves, j) for j in range(i, min(i + a.batch, len(waves)))]
            feats = proc(chunk, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
            with torch.no_grad():
                ids = model.generate(feats, max_new_tokens=64)
            hyps.extend([t.lower().strip() for t in proc.batch_decode(ids, skip_special_tokens=True)])
        w = corpus_wer(texts, hyps)
        sub = dele = ins = n = 0
        for r, h in zip(texts, hyps):
            s_, d_, i_, n_ = error_breakdown(r, h)
            sub += s_; dele += d_; ins += i_; n += n_
        rows.append({"cond": cond, "wer": round(w, 4), "sub": sub, "del": dele, "ins": ins,
                     "sec": round(time.time() - t0, 1)})
        print(f"{cond:>12} wer={w:.4f} S/D/I={sub}/{dele}/{ins} {rows[-1]['sec']}s", flush=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = {"exp": "voice-slice/dcu-matrix", "model": a.model, "n": len(items),
            "device": torch.cuda.get_device_name(0), "rows": rows,
            "wer": {r["cond"]: r["wer"] for r in rows}}
    (out / "metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"wer": data["wer"], "dev": data["device"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
