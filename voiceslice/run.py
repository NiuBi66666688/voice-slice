"""CLI: python -m voiceslice.run --data <parquet|dir> --out reports/run1

条件写法（逗号分隔）：
  clean, white@10, white@5, babble@10, reverb@0.5, far@10
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import numpy as np

from .data import load_items
from .degrade import babble, far, reverb, white
from .metrics import error_breakdown, risk_coverage
from .report import plot, write_json, write_markdown
from .wer import corpus_wer, wer


def apply(cond: str, x, others, seed):
    """把条件字符串变成波形。返回 None 表示原样。"""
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
        parts = arg.split(":")
        rt60 = float(parts[0]) if parts else 0.5
        snr = float(parts[1]) if len(parts) > 1 else 10.0
        return far(x, rt60=rt60, snr_db=snr, seed=seed)
    raise ValueError(f"unknown condition: {cond}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="voiceslice")
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="small")
    ap.add_argument("--conditions", default="clean,white@10,white@5,babble@10,reverb@0.5,far@10:5")
    ap.add_argument("--snr", default="", help="向后兼容：等价于 white@x")
    ap.add_argument("--out", default="reports/run1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--vad", action="store_true")
    args = ap.parse_args(argv)

    from faster_whisper import WhisperModel

    items = load_items(args.data)
    if args.limit:
        items = items[: args.limit]
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if args.snr:
        conds = ["clean"] + [f"white@{s}" for s in args.snr.split(",") if s.strip()]
    others = [x for x, _ in items]

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type,
                         cpu_threads=args.threads)

    rows, per_utt = [], []
    for cond in conds:
        refs, hyps, lat, conf = [], [], [], []
        sub = dele = ins = nwords = 0
        for i, (x, ref) in enumerate(items):
            y = apply(cond, x, others, i)
            t0 = time.time()
            segs, info = model.transcribe(y, language="en", beam_size=args.beam,
                                          vad_filter=args.vad, word_timestamps=False)
            segs = list(segs)
            hyp = " ".join(s.text for s in segs).strip()
            lat.append(time.time() - t0)
            refs.append(ref.strip().lower())
            hyps.append(hyp.lower())
            lp = float(np.mean([s.avg_logprob for s in segs])) if segs else -3.0
            conf.append(lp)
            s_, d_, i_, n_ = error_breakdown(refs[-1], hyps[-1])
            sub += s_; dele += d_; ins += i_; nwords += n_
            per_utt.append({"cond": cond, "id": i, "wer": round(wer(refs[-1], hyps[-1]), 4),
                            "logprob": round(lp, 4)})
        w = corpus_wer(refs, hyps)
        correct = [u["wer"] < 0.5 for u in per_utt if u["cond"] == cond]
        _, _, aurc = risk_coverage(conf, correct)
        rows.append({"cond": cond, "wer": round(w, 4),
                     "sub": sub, "del": dele, "ins": ins,
                     "sub_rate": round(sub / max(1, nwords), 4),
                     "del_rate": round(dele / max(1, nwords), 4),
                     "ins_rate": round(ins / max(1, nwords), 4),
                     "aurc": round(aurc, 4)})
        print(f"{cond:>14}  wer={w:.4f}  S/D/I={sub}/{dele}/{ins}  aurc={aurc:.3f}", flush=True)

    data = {"exp": "voice-slice/degradation-matrix", "model": args.model, "n": len(items),
            "beam": args.beam, "vad": args.vad, "compute_type": args.compute_type,
            "device": args.device,
            "wer": {r["cond"]: r["wer"] for r in rows},
            "rows": rows,
            "lat_p50_s": round(float(np.median(lat)), 3),
            "lat_p95_s": round(float(np.percentile(lat, 95)), 3)}
    out = Path(args.out)
    write_json(out, data)
    write_markdown(out, data)
    write_utterances(out, per_utt)
    plot(out, data["wer"])
    print(json.dumps({k: v for k, v in data.items() if k not in ("rows",)}, ensure_ascii=False))
    return 0


def write_utterances(out: Path, per_utt) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "utterances.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for u in per_utt:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
