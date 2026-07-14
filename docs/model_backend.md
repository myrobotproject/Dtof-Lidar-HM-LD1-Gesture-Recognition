# Model Backend Interface

The runtime pipeline is model-agnostic after preprocessing:

```text
40x30 depth
  -> range gate, default <= 1.0 m
  -> pseudocolor RGB
  -> resize to 384x288
  -> landmark backend
```

Backends live in:

```text
src/hm_ld1_gesture/backends.py
```

## Required Return Types

A backend must return a `LandmarkResult`:

```python
LandmarkResult(
    hands=[
        HandLandmarks(
            handedness="Right",
            handedness_score=0.98,
            landmarks=[Landmark(x, y, z), ...],        # 21 image-normalized points
            world_landmarks=[Landmark(x, y, z), ...],  # optional model world points
        )
    ]
)
```

The visualization and JSONL writer expect the 21-point MediaPipe hand topology:

```text
0 wrist
1..4 thumb
5..8 index
9..12 middle
13..16 ring
17..20 pinky
```

## Adding a Backend

1. Add a class derived from `BaseLandmarkBackend`.
2. Implement `detect(self, rgb, timestamp_ms)`.
3. Register the backend name in `create_backend(args)`.
4. Extend the CLI `--backend` choices in `src/hm_ld1_gesture/cli.py`.

The backend receives an RGB `numpy.ndarray` shaped:

```text
height=288, width=384, channels=3
```

unless the user overrides `--input-width` or `--input-height`.

## Current Default

The built-in backend is:

```text
--backend mediapipe
--model models/mediapipe/hand_landmarker.task
```

It uses MediaPipe Tasks `HandLandmarker` in video mode.

