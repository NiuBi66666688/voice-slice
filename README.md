# voice-slice

2620 条 LibriSpeech，五小时四十分钟的英文测试集，我一条一条叠上噪声，看 Whisper-small 从哪一档开始撑不住。

![WER](reports/wer_curve.png)

跑完整流程和现场记录在 [docs/REPORT.md](docs/REPORT.md)，可以点着看的那版在 [在线页面](https://niubi66666688.github.io/voice-slice/)。

## 跑出来的数

干净的时候词错误率 17.9%，白噪声 10 分贝 19.2%，5 分贝 22.7%，混响 0.5 秒 20.2%，人声干扰 5 分贝 27.8%，远场（混响加噪声）31.6%。

插入数在噪声里涨得最快：干净音频 142 次，白噪声 5 分贝 502 次，人声干扰那档 1223 次，八倍多。

有意思的是远场那档。它的插入（1061）比人声干扰低，删除却更多。人声是在诱导模型编词，混响和噪声更多是让它漏字。

## 怎么跑

```bash
pip install -r requirements.txt
python -m voiceslice.run --data data/ls-dummy.parquet --limit 20 --out reports/demo
cat reports/demo/report.md
```

仓库里带的样例是 73 条，两分钟跑完。要跑全量就换 `--data`，指向一个文件夹，里面放 wav 和同名 txt，或者一个 HF 导出的 parquet（列名 `audio` 和 `text`）。

在加速卡上跑用另一个入口，它读解码好的 npy，不依赖 faster-whisper：

```bash
python tools/gpu_matrix.py --root /path/to/npy_dir --batch 32 --out reports/full
```

## 想改什么

换模型直接在命令后面加 `--model medium`，或者给它一个本地目录。

换噪声去 `voiceslice/degrade.py`。里面四个函数，白噪声、人声叠加、卷积混响、远场组合，签名都是吃波形、吐波形，加一个自己的照抄结构就行。

要加指标看 `voiceslice/metrics.py`。`error_breakdown` 是编辑距离的回溯，改成替换/删除/插入之外的分法也不难。

要换切片维度，改 `tools/gpu_matrix.py` 里那个信噪比循环，词表、语速、时长都能拿来当切分轴。

## 现在还站不住的地方

只有英文。中文那边我试了 AISHELL，整个包 15 GB，为了 717 条测试样本不值得下。

混响用的是合成冲激响应，一条指数衰减的白噪声曲线，不是实测房间。真实房间的低频驻波它给不了。

beam 那个结论只在这批短句上成立。我给的猜测是句子太短加上长度惩罚，没验证，换成长音频可能就反过来了。

## 许可

代码 MIT。数据是 LibriSpeech（openslr.org/12），CC BY 4.0，转载引用请署名。权重来自 openai/whisper，MIT。
