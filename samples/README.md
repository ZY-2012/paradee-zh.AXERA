# Samples

板端 hybrid（decoder CPU int8 + head NPU3）输出：

| 文件 | 文本 | 时长 |
|---|---|---:|
| `hybrid/ax_00_zh.wav` | 你好。 | 1.35 s |
| `hybrid/ax_02_zh.wav` | 今天天气很好，我们一起去公园散步吧。 | 4.35 s |
| `hybrid/ax_03_zh.wav` | 会议定在下周三下午三点，地点是十二楼的会议室。 | 5.28 s |
| `hybrid/ax_09_zh_long.wav` | 人工智能正在改变我们的生活，语音合成技术可以让机器用自然的声音说话。 | 8.59 s |
| `hybrid/ax_04_en.wav` | The quick brown fox jumps over the lazy dog. | 3.23 s |
| `hybrid/ax_05_en.wav` | Hello, welcome to the Paradee text to speech demo. | 3.48 s |
| `hybrid/ax_10_en_long.wav` | The meeting will be held in the conference room on the twelfth floor. Please arrive ten minutes early and bring your notes. | 7.15 s |

head 均为 NPU3：常规句 `head_h512`；多句按标点切分/按长度合并。