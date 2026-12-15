# voice-slice

2620 条 LibriSpeech，六种退化条件，在国产加速卡上跑一遍，看 Whisper 从哪一档开始撑不住。

![WER](reports/wer_curve.png)

数字和过程写在 [docs/REPORT.md](docs/REPORT.md)，带交互的版本在 [docs/index.html](docs/index.html)。

## 数字

<!-- MATRIX:START -->
跑完会自动填（先占位）
<!-- MATRIX:END -->

旧的单维结果：

LibriSpeech 的 73 条英文音频，faster-whisper small，int8，CPU 8 线程，beam=5：

| 条件 | WER |
|---|---|
| 干净 | 0.2619 |
| 10 dB | 0.3310 |
| 5 dB | 0.4280 |
| 0 dB | 0.6705 |

p50 2.40s，p95 3.02s。

这组数字有坑：干净的 WER 26% 比 whisper-small 公开水平（7-8%）高出一截。
我怀疑是 int8 量化加 greedy 解码、没开 VAD 造成的，还没排干净。
73 条样本也偏少，bootstrap 置信区间差不多 ±9 个点，别当精确值看。

## 跑起来

```bash
pip install -r requirements.txt
python -m voiceslice.run --data data/ls-dummy.parquet --out reports/run1
cat reports/run1/report.md
```

没有现成数据也行，`--data` 指一个文件夹，里面放 `*.wav` 和同名 `*.txt`。

想只看几条：

```bash
python -m voiceslice.run --data data/ls-dummy.parquet --limit 10 --out reports/demo
```

## 换成你自己的东西

| 想改什么 | 在哪改 |
|---|---|
| 模型 | `--model medium`，或者直接给本地目录 |
| 噪声 | `voiceslice/noise.py` 里的 `add_noise`，换成 babble、混响、削波都行 |
| 指标 | `voiceslice/wer.py`，要 CER 就换个分子分母 |
| 切片维度 | `run.py` 里那个 snr 循环，改成口音/语速/时长分桶 |

## 现在只做了这些

- 只测了白噪声，babble 和远场没碰
- 只有英文，中文数据还没接
- 没有 VAD，长音频头和尾的空隙会拖低结果
- 没做过和 fp16 的对照，不知道 int8 掉了多少

## 许可

代码 MIT。数据是 LibriSpeech（openslr.org），CC BY 4.0，转发或引用时请署名。
权重来自 openai/whisper 和 Systran/faster-whisper，都是 MIT。详见 DATA_LICENSES.md。