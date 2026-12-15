# DCU 踩坑记录

跑在华中 A 区 113 组（异构加速卡 BW 64GB，DTK 25.04.1，torch 2.4.1+das）。

## 1. 容器里没有音频解码器

`soundfile` / `librosa` / `ffmpeg` 都没有，`pip install soundfile` 后导入报
`OSError: libsndfile.so`。容器无外网，装不了系统库。

**解法**：在容器外解码成 `.npy`（float16，16kHz），容器只读 npy。
2,620 条 LibriSpeech 解出来 622 MB，传一次用到底。

## 2. 分区名有隐藏字符

`sinfo -h -o "%P"` 显示 `kshdtest01`，实际是 `kshdtest01`（少个 e 就 Invalid partition）。
用 `sinfo -h -o "%P" | od -c` 看真实字节。

## 3. Notebook 的 PID 1 杀不掉

容器里 `kill -TERM 1` / `kill -9 1` 都会被守护进程拉起，平台侧仍显示"运行中"。
**关机只能从控制台点**。

## 4. 「加速卡数量」单选框点不动

1–8 是双层嵌套 radio，Playwright 报 strict violation；
css 索引、键盘方向键、label 文本全部失败。8 卡只能人工点。

## 5. faster-whisper 与 transformers 结果不一致

同一批音频、同一模型：

| 后端 | babble@5 WER |
|---|---|
| CPU，faster-whisper，int8 | 0.3539 |
| DCU，transformers，fp16 | 0.4148 |

差 6 个点。量化精度是**不能忽略的变量**，报结果必须写清后端。

## 6. 批处理甜点

Whisper-small 在 BW 上：

| batch | clip/s |
|---|---|
| 1 | 0.37 |
| 8 | 3.40 |
| 16 | 6.10 |
| 32 | 7.16 |

16 之后边际收益掉到 17%。服务端默认取 16。
