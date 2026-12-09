# 颐安 · 银龄智护系统｜VigilCar RCAV

江西财经大学 VigilCar 队伍。RCAV（Risk-Constrained Active Verification）是居家异常事件的决策模块。它记录视觉、语音与语义证据，根据证据缺口和时间成本选择复看、询问或重听，并用独立规则处理明确求助、超时及故障。

## 1. 先运行离线版

需要 Python 3.10 或以上。以下命令在仓库根目录运行，无需安装模型。

```powershell
python -m unittest discover -s tests -v
python -m rcav replay --output runs/replay.csv
python examples/console_bridge.py --case conflict
```

默认 JSON 为 12 条人工构造的冒烟场景。结果只能验证控制逻辑，表内时间是场景分支的设定值。CSV 每行对应一个场景及一种策略，包含动作轨迹和判定原因。

## 2. 用电脑外设或现有 R1 图像流试跑

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-live.txt
.\.venv\Scripts\python.exe -m rcav live --camera 0 --whisper base --manual-only
```

Linux 将 `\.venv\Scripts\python.exe` 替换为 `.venv/bin/python`。需要可用的摄像头、麦克风和支持 OpenCV 图形窗口的桌面。用 `--camera 1` 切换采集设备，或用 `--camera` 传入团队已经验证可用的 OpenCV 图像流地址。已知型号的麦克风可通过 `--mic` 指定设备序号。

首次启动会下载 YOLO11n-Pose 和 Faster-Whisper 权重。离线时给 `--weights` 指定本地 `.pt` 文件，给 `--whisper` 指定本地 Faster-Whisper 模型目录。Windows 默认尝试调用本地中文系统语音。可用 `--no-tts` 关闭播报并看终端提示。Linux 桌面模式会打印问题，可通过接入层调用团队已有扬声器。

在画面窗口按 **空格** 打开一个手动核验事件，按 **H** 模拟明确求助，按 **Q** 退出。在终端出现 `[MIC] recording` 时回答。去掉 `--manual-only` 可试跑持续躺卧触发。桌面版按单人场景设计，跟踪确认后才读姿态。坐姿、弯腰、遮挡或多人时可能得到未知状态。默认语音录音窗口约 3 秒，速度较慢的 CPU 可先用 `--whisper tiny`。听不清、输入掉线或超时会保留人工核查。

现场响应由本机终端、提示音和 JSONL 记录组成，默认省略转录原文。仅在使用授权演示音频时，可用 `--log-transcript` 让本地日志同时记录识别文本。录像前分别核对事件日志、提示音和报警接收人实际看到的结果。

## 3. 增量接入已有 R1 EDU 程序

保留原本的相机、姿态、测距、运动许可、停车与语音接口。在原状态机进入问询的位置接入 `rcav.incident.run_incident`。先在静止 R1 或电脑外设上验收四个响应分支。要验证受控接近，使用现有的运动控制程序，记录停车请求、SDK 回执和物理停稳的三个时间点。

| 回调或参数 | 项目要接的实际输入和输出 |
| --- | --- |
| `initial` | 本次事件的当前姿态、视觉质量、异常持续秒数、可见性、目标 ID 和单调时间戳 |
| `observe(timeout)` | 等待同一相机或已核实的第二视角提供新画面，返回新的 `Vision` |
| `listen(prompt, timeout)` | 使用已有播报与 Whisper 流程，返回 `Speech`；时间戳记在实际证据生成时 |
| `respond(action, event_id, reason)` | 接回真实的本地 `alert/review/fault/continue` 处理分支 |
| `log(entry)` | 使用 `JsonlLog` 或接入已有日志函数 |

视觉接入可直接使用 `vision_from_keypoints(...)`，输入为 COCO-17 的 `(x, y, confidence)`。状态采用 `upright / lying / unknown`。语音状态采用 `unasked / heard / silent / fault`。设备失效设置 `device_ok=False`，遮挡仍可将 `device_ok` 保持为真，并将 `visible` 设为假。不要把读取当前缓存的时间当作图像采集时间。目标切换后新目标的画面不能解除旧目标的异常。多摄仅在现有程序能确认同一目标或受控单人时接入，跨镜身份关联需单独验证。

```python
from rcav.incident import JsonlLog, run_incident
from rcav.policy import Config

# 以下回调由原有项目提供，签名与上表一致。
result = run_incident(
    Config.load(),
    initial=existing_latest_vision,
    observe=existing_observe,
    listen=existing_speech_turn,
    respond=existing_local_response,
    log=JsonlLog("runs/r1_incidents.jsonl"),
)
```

设备回调遵守传入的超时，返回前结束录音及当前播放动作。保护层会在适配器阻塞时结束等待，但 Python 无法强行取消已在设备端执行的操作。原有运动互锁、紧急停止和人工接管由已有控制程序保障。回调运行时间与现场消息送达时间应另行实测。

R1 厂商麦克风、TTS 和运动接口随固件和项目代码而异。本仓库提供主机版实现和回调契约。向已验证的 R1 扬声器、麦克风或图像 API 接入时，以队伍实际 SDK 和固件为准。

## 4. 可选的 GPT 语义适配

主机可通过 `--llm-url` 传入完整 Chat Completions 地址，通过 `--llm-model` 指定服务上的模型。凭据从进程环境变量 `RCAV_LLM_KEY` 获取。传给该服务的是转录文字，默认运行使用本地规则。现有 R1 工程可通过 `parser=` 传入同签名解析器。

模型 JSON 只允许 `intent`（help、decline 或 unknown）、`difficulty` 与 `conflict` 两个布尔字段。明确求助、准许恢复、故障处理与动作选择都由本地规则和 RCAV 完成。模型解析结果只能标出需进一步核验的线索。请使用测试者授权的演示文本连接外部服务。

## 5. 答辩实验怎么填

- 主对照包括 `vision`、实际原版、`fixed_llm` 和 `rcav`。仓库的 `legacy_proxy` 是用于运行框架的固定顺序近似。正式实验用队伍已有原版的实际输出替换这一列。
- 让 B3 和 RCAV 共享同一姿态输入、转录、事先缓存的语义返回与核验时限。场景 JSON 的 `semantics` 可用转录原文作键保存一次模型解析，同一场景在 `actions` 中为每个可能被选择的动作提供耗时和新增证据。
- `no_quality` 使用二元可用性，省略软质量分与质量门槛。 `no_cost` 去掉时间成本惩罚，保留硬预算。 `fixed_llm` 使用固定排序与同样的可行性筛选。 `no_fallback` 在两项传感能力同时失效或语义服务失败且缺少明确意图时记为未处置，仅在离线回放开放。
- `help_misses` 统计未产生直接求助通知、人工核查或故障接管提示的求助事件。三种响应必须另行报告。实际人工是否接收和处置应单独记录。 `false_alerts` 以非求助事件为分母，人工核查单列。
- 两人独立核查标签，以人员和原始录音、视频为单位将开发与测试分开。冻结配置，再填主对照和消融数据。报告原始计数、实际事件延迟、失败例及设备版本。

### 资料

- [Tîrziu 等，2025 年跌倒监测与语音核验](https://doi.org/10.3390/fi17080324)
- [Zoughalian 等，2026 年社会机器人多模态响应](https://doi.org/10.1109/SII64115.2026.11404566)
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11)
- [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)
