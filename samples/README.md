# Samples

板端 hybrid（decoder CPU + head NPU）输出：

| 文件 | 文本 | 时长 | mel vs host |
|---|---|---|---|
| `hybrid/ax_00_zh.wav` | 你好。 | 1.35 s | 0.9996 |
| `hybrid/ax_01_zh.wav` | 今天很好。 | 1.85 s | 0.9992 |
| `hybrid/ax_02_zh.wav` | 今天天气很好，我们一起去公园散步吧。 | 4.35 s | 0.9989 |
| `hybrid/ax_03_zh.wav` | 会议定在下周三下午三点，地点是十二楼的会议室。 | 5.28 s | 0.9991 |
| `hybrid/ax_04_en.wav` | The quick brown fox jumps over the lazy dog. | 3.23 s | 0.9976 |
| `hybrid/ax_05_en.wav` | Hello, welcome to the Paradee text to speech demo. | 3.48 s | 0.9977 |
| `hybrid/ax_06_en.wav` | Speech synthesis on AX650 runs faster than real time. | 4.75 s | 0.9984 |
| `hybrid/ax_07_zh.wav` | 这个 PR 我下午再 review 一下，CI 通过就 merge。 | 4.55 s | 0.9986 |
| `hybrid/ax_08_mix.wav` | This is a bilingual test: 你好，世界。 | 3.58 s | 0.9988 |
| `hybrid/synth_hybrid.wav` | 会议定在下周三下午三点，地点是十二楼的会议室。请提前十分钟到达，并带上项目进度报告。 | 9.57 s | 0.9976 |

head 均为 NPU3：常规句 `head_h512`，长句 `head_h1024`。
