"""CLI: python -m voiceslice.run --data <parquet|dir> --out reports/run1"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

from .data import load_items
from .noise import add_noise
from .report import write_json, write_markdown, plot
from .wer import corpus_wer, bootstrap_ci


def main(argv=None):
    ap = argparse.ArgumentParser(prog="voiceslice")
    ap.add_argument("--data", required=True, help="parquet 文件或音频文件夹（同名 .txt 为标注）")
    ap.add_argument("--model", default="small", help="faster-whisper 模型名或本地目录")
    ap.add_argument("--snr", default="10,5,0", help="噪声信噪比列表，逗号分隔；clean 总会跑")
    ap.add_argument("--out", default="reports/run1")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条，0=全部")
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
    snrs = [None] + [float(s) for s in args.snr.split(",") if s.strip()]
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type,
                         cpu_threads=args.threads)

    rows, lat = [], []
    for snr in snrs:
        refs, hyps = [], []
        for i, (x, ref) in enumerate(items):
            if snr is not None:
                x = add_noise(x, snr, seed=i)
            t0 = time.time()
            segs, _ = model.transcribe(x, language="en", beam_size=args.beam,
                                       vad_filter=args.vad)
            hyp = " ".join(s.text for s in segs).strip()
            lat.append(time.time() - t0)
            refs.append(ref.strip().lower()); hyps.append(hyp.lower())
        key = "clean" if snr is None else f"snr{int(snr)}"
        lo, hi = bootstrap_ci(refs, hyps, seed=0)
        rows.append({"cond": key, "wer": round(corpus_wer(refs, hyps), 4),
                     "ci95": [round(lo, 4), round(hi, 4)]})
        print(f"{key:>6}  wer={rows[-1]['wer']:.4f}  ci95=[{lo:.3f},{hi:.3f}]", flush=True)

    data = {"exp": "voice-slice/wer-degradation", "model": args.model, "n": len(items),
            "beam": args.beam, "device": args.device, "compute_type": args.compute_type,
            "wer": {r["cond"]: r["wer"] for r in rows},
            "ci95": {r["cond"]: r["ci95"] for r in rows},
            "lat_p50_s": round(sorted(lat)[len(lat)//2], 3),
            "lat_p95_s": round(sorted(lat)[int(len(lat)*0.95)], 3)}
    out = Path(args.out)
    write_json(out, data); write_markdown(out, data); plot(out, data["wer"])
    print(json.dumps({k: v for k, v in data.items() if k != "ci95"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
