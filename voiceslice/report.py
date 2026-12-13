"""出报告：JSON + Markdown + 曲线图。"""
from __future__ import annotations
import json
from pathlib import Path


def write_json(out: Path, data: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "metrics.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def write_markdown(out: Path, data: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "report.md"
    lines = [f"# {data['exp']}", "",
             f"- model: {data['model']}",
             f"- n: {data['n']}",
             f"- latency p50/p95: {data['lat_p50_s']}s / {data['lat_p95_s']}s", "",
             "| 条件 | WER |", "|---|---|"]
    for k, v in data["wer"].items():
        lines.append(f"| {k} | {v:.4f} |")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def plot(out: Path, wer_map: dict) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    out.mkdir(parents=True, exist_ok=True)
    order = ["clean", "snr10", "snr5", "snr0"]
    xs = [k for k in order if k in wer_map]
    ys = [wer_map[k] * 100 for k in xs]
    fig, ax = plt.subplots(figsize=(5, 3), dpi=140)
    ax.plot(range(len(xs)), ys, marker="o", color="#c0392b")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(["clean", "10dB", "5dB", "0dB"])
    ax.set_ylabel("WER (%)")
    ax.set_title("WER vs noise")
    ax.grid(alpha=0.3)
    p = out / "wer_curve.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p
