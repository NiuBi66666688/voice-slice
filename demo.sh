#!/usr/bin/env bash
# 演示：20 条音频，约 40 秒
set -e
pip install -q -r requirements.txt
python -m voiceslice.run --data data/ls-dummy.parquet --limit 20 --out reports/demo
echo
echo "看这三样："
echo "  reports/demo/report.md    WER 表"
echo "  reports/demo/metrics.json 机器可读"
echo "  reports/demo/wer_curve.png 曲线"
