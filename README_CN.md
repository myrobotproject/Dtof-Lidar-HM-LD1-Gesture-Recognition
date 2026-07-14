# HM-LD1 DToF 手部关键点检测

[English README](README.md)

本项目把 HM-LD1 DToF 相机整理成一个可复现的实时手部关键点检测开源项目。

默认流程：

```text
HM-LD1 UVC 相机
  -> 实时读取 40x30 深度图
  -> 清理 x 米以外的信息，只保留 x 米以内深度点
  -> x 默认等于 1.0，即默认只保留 1m 内深度
  -> 将过滤后的深度图转成伪彩色 RGB，默认 turbo
  -> 线性上采样到 384x288
  -> 输入手部关键点检测模型，默认 MediaPipe HandLandmarker
  -> 实时显示 21 个手部关键点，并可保存 JSONL
```

关键点检测模型可以替换。默认 backend 是 MediaPipe，替换入口在
`src/hm_ld1_gesture/backends.py`。

## 目录结构

```text
.
├── CMakeLists.txt
├── cpp/hm_ld1_frame_stream.cpp
├── src/hm_ld1_gesture/
│   ├── cli.py
│   ├── frame_stream.py
│   ├── preprocess.py
│   ├── backends.py
│   └── visualization.py
├── scripts/
│   ├── setup_venv.sh
│   ├── download_models.sh
│   ├── build_frame_stream.sh
│   ├── run_live.sh
│   └── run_headless.sh
├── examples/offline_saved_frame.sh
├── models/mediapipe/
├── requirements.txt
├── README.md
└── README_CN.md
```

## 环境要求

建议 Ubuntu 22.04 / WSL2，Python 3.10。

```bash
sudo apt update
sudo apt install -y build-essential cmake python3 python3-venv python3-pip curl
```

还需要 HM-LD1 SDK 源码。默认目录结构：

```text
parent-directory/
├── Dtof-SSL-HM-LD1-sdk/
└── HM_LD1_gesture_recognition/
```

如果 SDK 在别处，构建时设置 `HM_LD1_SDK_ROOT`。

## 安装和构建

在本项目根目录执行：

```bash
./scripts/setup_venv.sh
source .venv/bin/activate
./scripts/download_models.sh
./scripts/build_frame_stream.sh
```

SDK 自定义位置：

```bash
HM_LD1_SDK_ROOT=/path/to/Dtof-SSL-HM-LD1-sdk ./scripts/build_frame_stream.sh
```

## WSL2 挂载相机

Windows PowerShell：

```powershell
usbipd list
usbipd attach --wsl --busid 4-7
```

BUSID 以 `usbipd list` 当前显示为准。

WSL 中检查：

```bash
lsusb
ls /dev/video*
```

正常应能看到 `3361:0103` 设备和 `/dev/video0`。

## 实时运行

```bash
source .venv/bin/activate
./scripts/run_live.sh --uvc-device /dev/video0
```

上面的默认命令等价于：

```bash
./scripts/run_live.sh \
  --uvc-device /dev/video0 \
  --max-depth-m 1.0 \
  --colormap turbo \
  --input-width 384 \
  --input-height 288 \
  --resize-interpolation linear \
  --backend mediapipe
```

退出窗口：`q` 或 `Esc`。

## 保存关键点 JSONL

```bash
./scripts/run_live.sh \
  --uvc-device /dev/video0 \
  --landmark-jsonl outputs/landmarks.jsonl
```

检测到手时，每一帧会包含：

```text
hands[].handedness
hands[].handedness_score
hands[].landmarks[0..20]
hands[].world_landmarks[0..20]
```

## 无界面快照

```bash
./scripts/run_headless.sh \
  --uvc-device /dev/video0 \
  --max-frames 10 \
  --print-every 1
```

默认输出：

```text
outputs/hm_ld1_hand_landmarks.png
outputs/hm_ld1_hand_landmarks.jsonl
```

## 调整 x 米深度范围

核心参数是 `--max-depth-m`。默认 `1.0`，表示清理 1m 以外的深度点。

```bash
# 只保留 0.8m 内深度
./scripts/run_live.sh --uvc-device /dev/video0 --max-depth-m 0.8

# 只保留 1.2m 内深度
./scripts/run_live.sh --uvc-device /dev/video0 --max-depth-m 1.2
```

如果 1m 内背景干扰较多，可以尝试最近连通区域：

```bash
./scripts/run_live.sh \
  --uvc-device /dev/video0 \
  --crop-mode closest \
  --near-band-mm 600 \
  --min-hand-pixels 2
```

## 替换关键点检测模型

默认模型：

```bash
--backend mediapipe --model models/mediapipe/hand_landmarker.task
```

替换模型步骤：

1. 在 `src/hm_ld1_gesture/backends.py` 中实现继承 `BaseLandmarkBackend` 的类。
2. 返回统一的 `LandmarkResult`，其中包含若干 `HandLandmarks`。
3. 在 `create_backend()` 中注册新的 backend 名称。
4. 运行时通过 `--backend` 和 `--model` 指定。

这样可以复用前面的深度过滤、伪彩、上采样、可视化和 JSONL 输出流程。

更详细的返回类型和 21 点拓扑说明见 `docs/model_backend.md`。

## 注意事项

MediaPipe HandLandmarker 原本是自然 RGB 手部模型。本项目把 DToF 深度图转成伪彩 RGB
后输入模型，因此效果取决于过滤后的深度图是否仍然形成清晰的手形。

建议：

```text
手尽量在 x 米以内，默认 1m。
手部尽量占据更多 40x30 采样点。
减少同一深度范围内的背景干扰。
避免透明、强反光、纯黑吸光材料。
如果一直 Hands: 0，先看 1m 内有效点数量是否足够。
```

## 许可证

本仓库自有源码使用 MIT License。第三方 SDK、模型和 Python 包使用各自许可证，见
`THIRD_PARTY_NOTICES.md`。
