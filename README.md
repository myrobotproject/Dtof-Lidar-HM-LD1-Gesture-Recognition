# HM-LD1 DToF Hand Landmark Detection


This project provides a reproducible real-time pipeline for hand landmark
detection from the HM-LD1 DToF camera depth stream.

The default pipeline is:

```text
HM-LD1 UVC camera
  -> read 40x30 depth frames in real time
  -> remove all depth values farther than x meters
  -> keep only depth values within x meters, default x = 1.0
  -> convert the filtered depth image to pseudocolor RGB, default turbo
  -> upsample to 384x288, default linear interpolation
  -> run a hand landmark detector, default MediaPipe HandLandmarker
  -> visualize 21 hand landmarks and optionally write JSONL results
```

The landmark backend is intentionally isolated in `src/hm_ld1_gesture/backends.py`.
MediaPipe is the default backend, but another hand landmark model can be added by
implementing the same `BaseLandmarkBackend` interface and wiring it in
`create_backend()`.

## Repository Layout

```text
.
├── CMakeLists.txt                         # Builds the HM-LD1 frame streamer
├── cpp/hm_ld1_frame_stream.cpp            # HM-LD1 SDK -> binary depth stream
├── src/hm_ld1_gesture/
│   ├── cli.py                             # Main realtime CLI
│   ├── frame_stream.py                    # Binary frame reader and depth filtering helpers
│   ├── preprocess.py                      # Depth -> pseudocolor RGB -> 384x288
│   ├── backends.py                        # Replaceable hand landmark backend
│   └── visualization.py                   # OpenCV UI and drawing helpers
├── scripts/
│   ├── setup_venv.sh
│   ├── download_models.sh
│   ├── build_frame_stream.sh
│   ├── run_live.sh
│   └── run_headless.sh
├── examples/offline_saved_frame.sh
├── models/mediapipe/                      # Downloaded model lives here
├── requirements.txt
├── README.md
└── README_CN.md
```

## Requirements

Tested on Ubuntu 22.04 / WSL2 with Python 3.10.

System packages:

```bash
sudo apt update
sudo apt install -y build-essential cmake python3 python3-venv python3-pip curl
```

You also need the HM-LD1 SDK source tree. By default the build script expects it
next to this repository:

```text
parent-directory/
├── Dtof-SSL-HM-LD1-sdk/
└── HM_LD1_gesture_recognition/
```

If the SDK is elsewhere, set `HM_LD1_SDK_ROOT` before building.

## Setup

From the repository root:

```bash
./scripts/setup_venv.sh
source .venv/bin/activate
./scripts/download_models.sh
./scripts/build_frame_stream.sh
```

If the HM-LD1 SDK is in a custom location:

```bash
HM_LD1_SDK_ROOT=/path/to/Dtof-SSL-HM-LD1-sdk ./scripts/build_frame_stream.sh
```

## Attach the Camera in WSL2

On Windows PowerShell:

```powershell
usbipd list
usbipd attach --wsl --busid 4-7
```

Use the current BUSID shown by `usbipd list`.

In WSL:

```bash
lsusb
ls /dev/video*
```

The camera should appear as a `3361:0103` SMiTSense / HM-LD1 device and expose
`/dev/video0` or another `/dev/video*` node.

## Run Live

Default live command:

```bash
source .venv/bin/activate
./scripts/run_live.sh --uvc-device /dev/video0
```

This is equivalent to:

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

Press `q` or `Esc` to exit.

## Save JSONL Results

```bash
./scripts/run_live.sh \
  --uvc-device /dev/video0 \
  --landmark-jsonl outputs/landmarks.jsonl
```

Each JSONL row represents one frame. When a hand is detected, the row includes:

```text
hands[].handedness
hands[].handedness_score
hands[].landmarks[0..20]
hands[].world_landmarks[0..20]
```

The normalized `landmarks` are MediaPipe image coordinates. The
`world_landmarks` are model-estimated world coordinates.

## Headless Snapshot

```bash
./scripts/run_headless.sh \
  --uvc-device /dev/video0 \
  --max-frames 10 \
  --print-every 1
```

Default outputs:

```text
outputs/hm_ld1_hand_landmarks.png
outputs/hm_ld1_hand_landmarks.jsonl
```

## Tuning the Depth Gate

The main gate is `--max-depth-m`. Default is `1.0`, meaning all depth values
farther than 1 meter are removed before pseudocolor conversion.

Examples:

```bash
# Keep only depth points within 0.8 m.
./scripts/run_live.sh --uvc-device /dev/video0 --max-depth-m 0.8

# Keep depth points within 1.2 m.
./scripts/run_live.sh --uvc-device /dev/video0 --max-depth-m 1.2
```

If there are many objects inside the depth gate, try the closest connected
component mode:

```bash
./scripts/run_live.sh \
  --uvc-device /dev/video0 \
  --crop-mode closest \
  --near-band-mm 600 \
  --min-hand-pixels 2
```

## Replacing the Landmark Model

The default backend is MediaPipe:

```bash
--backend mediapipe --model models/mediapipe/hand_landmarker.task
```

To add another model:

1. Implement a class derived from `BaseLandmarkBackend` in
   `src/hm_ld1_gesture/backends.py`.
2. Return a `LandmarkResult` containing zero or more `HandLandmarks`.
3. Register the backend name in `create_backend()`.
4. Run the same preprocessing pipeline and pass your model path with `--model`.

The rest of the pipeline, visualization, JSONL output, and frame handling can
remain unchanged.

See `docs/model_backend.md` for the expected return types and 21-point topology.

## Notes

MediaPipe HandLandmarker is trained for natural RGB hand images. This project
uses pseudocolor depth as an RGB-like input, so detection quality depends on
whether the filtered depth image still forms a hand-like shape. For better
results:

- Keep the hand inside the selected depth range.
- Make the hand occupy as many HM-LD1 40x30 samples as possible.
- Reduce background objects within the same depth gate.
- Avoid transparent, highly reflective, or very dark absorbing surfaces.

## License

This repository's own source code is released under the MIT License. Third-party
SDKs, models, and Python packages keep their own licenses; see
`THIRD_PARTY_NOTICES.md`.
