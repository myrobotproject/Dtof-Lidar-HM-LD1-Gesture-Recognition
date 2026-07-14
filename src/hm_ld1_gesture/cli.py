import argparse
import json
import os
import signal
import subprocess
import time

import cv2

from hm_ld1_gesture.backends import LANDMARK_NAMES, create_backend
from hm_ld1_gesture.frame_stream import (
    POINT_COUNT,
    depth_stats,
    normalize_depth_units,
    range_filter_depth,
    read_frame,
    segment_closest_component,
)
from hm_ld1_gesture.preprocess import INTERPOLATION_MODES, depth_to_pseudocolor_rgb
from hm_ld1_gesture.visualization import DISPLAY_LANDMARK_IDS, build_visualization


def landmark_to_dict(landmark, idx):
    return {
        "id": idx,
        "name": LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else str(idx),
        "x": float(landmark.x),
        "y": float(landmark.y),
        "z": float(landmark.z),
    }


def result_to_record(frame, result, timestamp_ms, range_depth, args):
    hands = []
    for hand_index, hand in enumerate(result.hands):
        hands.append({
            "hand_index": hand_index,
            "handedness": hand.handedness,
            "handedness_score": float(hand.handedness_score),
            "landmarks": [landmark_to_dict(landmark, idx) for idx, landmark in enumerate(hand.landmarks)],
            "world_landmarks": [landmark_to_dict(landmark, idx) for idx, landmark in enumerate(hand.world_landmarks)],
        })

    in_range_count, range_min, range_max = depth_stats(range_depth)
    return {
        "frame": int(frame.seq),
        "host_ns": int(frame.host_ns),
        "timestamp_ms": int(timestamp_ms),
        "valid_count": int(frame.valid_count),
        "depth_min": int(frame.depth_min),
        "depth_max": int(frame.depth_max),
        "max_depth_m": float(args.max_depth_m),
        "max_depth_mm": int(args.max_depth_mm),
        "in_range_count": int(in_range_count),
        "in_range_depth_min": int(range_min),
        "in_range_depth_max": int(range_max),
        "input_width": int(args.input_width),
        "input_height": int(args.input_height),
        "backend": args.backend,
        "hands": hands,
    }


def print_result(frame, result, args, range_depth):
    in_range_count, range_min, range_max = depth_stats(range_depth)
    range_label = f"in_{args.max_depth_m:g}m"
    if not result.hands:
        print(
            f"frame={frame.seq} valid={frame.valid_count} "
            f"{range_label}={in_range_count} range={range_min}..{range_max} hands=0",
            flush=True,
        )
        return

    for hand_index, hand in enumerate(result.hands):
        parts = [
            f"frame={frame.seq}",
            f"valid={frame.valid_count}",
            f"{range_label}={in_range_count}",
            f"range={range_min}..{range_max}",
            f"hand={hand_index}",
            f"handedness={hand.handedness}:{hand.handedness_score:.3f}",
        ]
        for idx in DISPLAY_LANDMARK_IDS:
            if idx < len(hand.landmarks):
                landmark = hand.landmarks[idx]
                name = LANDMARK_NAMES[idx]
                parts.append(f"{name}=({landmark.x:.3f},{landmark.y:.3f},{landmark.z:.3f})")
        print(" ".join(parts), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run HM-LD1 depth filtering, pseudocolor upsampling, and hand landmark detection."
    )
    parser.add_argument("--uvc-device", default="/dev/video0")
    parser.add_argument("--profile", default="mixed", choices=["pointcloud", "mixed", "depth"])
    parser.add_argument("--streamer", default="build/hm_ld1_frame_stream")
    parser.add_argument("--input-bin", default="", help="Read saved HM-LD1 binary frames instead of opening the UVC streamer.")
    parser.add_argument("--backend", default="mediapipe", choices=["mediapipe"])
    parser.add_argument("--model", default="models/mediapipe/hand_landmarker.task")
    parser.add_argument("--max-depth-m", type=float, default=1.0, help="Keep only depth points within this distance in meters.")
    parser.add_argument("--min-depth-m", type=float, default=0.001, help="Discard depth points closer than this distance in meters.")
    parser.add_argument("--colormap", default="turbo", choices=["turbo", "gray", "silhouette"])
    parser.add_argument("--input-width", type=int, default=384)
    parser.add_argument("--input-height", type=int, default=288)
    parser.add_argument("--resize-interpolation", default="linear", choices=sorted(INTERPOLATION_MODES))
    parser.add_argument("--crop-mode", default="full", choices=["full", "closest"])
    parser.add_argument("--near-band-mm", type=int, default=600)
    parser.add_argument("--min-hand-pixels", type=int, default=2)
    parser.add_argument("--roi-margin", type=int, default=2)
    parser.add_argument("--exclusion-border", type=float, default=0.03)
    parser.add_argument("--confidence-min", type=int, default=0)
    parser.add_argument("--area-bias", type=float, default=1.0)
    parser.add_argument("--num-hands", type=int, default=1)
    parser.add_argument("--min-hand-detection-confidence", type=float, default=0.1)
    parser.add_argument("--min-hand-presence-confidence", type=float, default=0.1)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--idle-timeout-ms", type=int, default=5000)
    parser.add_argument("--landmark-jsonl", default="")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--snapshot-path", default="")
    parser.add_argument("--hide-landmark-ids", action="store_true")
    parser.add_argument("--print-every", type=int, default=1)
    args = parser.parse_args(argv)

    if args.input_width <= 0 or args.input_height <= 0:
        raise SystemExit("--input-width and --input-height must be positive")
    if args.max_depth_m <= 0:
        raise SystemExit("--max-depth-m must be positive")
    if args.min_depth_m < 0 or args.min_depth_m > args.max_depth_m:
        raise SystemExit("--min-depth-m must be >= 0 and <= --max-depth-m")

    args.max_depth_mm = int(round(args.max_depth_m * 1000.0))
    args.min_depth_mm = int(round(args.min_depth_m * 1000.0))
    return args


def open_input(args):
    if args.input_bin:
        if not os.path.exists(args.input_bin):
            raise SystemExit(f"Input frame file not found: {args.input_bin}")
        return open(args.input_bin, "rb"), None

    if not os.path.exists(args.streamer):
        raise SystemExit(f"Frame streamer not found: {args.streamer}. Run scripts/build_frame_stream.sh first.")
    command = [
        args.streamer,
        "--uvc-device",
        args.uvc_device,
        "--profile",
        args.profile,
        "--idle-timeout-ms",
        str(args.idle_timeout_ms),
        "--max-frames",
        str(args.max_frames if args.max_frames > 0 else 0),
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    return process.stdout, process


def run(args):
    if args.backend == "mediapipe" and not os.path.exists(args.model):
        raise SystemExit(f"MediaPipe model not found: {args.model}. Run scripts/download_models.sh first.")

    input_stream, process = open_input(args)
    backend = create_backend(args)
    jsonl_file = open(args.landmark_jsonl, "w", encoding="utf-8") if args.landmark_jsonl else None

    frame_index = 0
    last_time = time.monotonic()
    fps = 0.0
    last_visualization = None
    try:
        while True:
            frame = read_frame(input_stream)
            if frame is None:
                break
            frame = normalize_depth_units(frame)

            now = time.monotonic()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            range_depth = range_filter_depth(frame.depth, args.min_depth_mm, args.max_depth_mm)
            segmentation = None
            input_depth = range_depth
            if args.crop_mode == "closest":
                segmentation = segment_closest_component(
                    range_depth,
                    frame.confidence,
                    max_depth_mm=args.max_depth_mm,
                    near_band_mm=args.near_band_mm,
                    min_pixels=args.min_hand_pixels,
                    roi_margin=args.roi_margin,
                    exclusion_border=args.exclusion_border,
                    confidence_min=args.confidence_min,
                    area_bias=args.area_bias,
                )
                if segmentation is not None:
                    input_depth = segmentation.hand_depth

            model_rgb = depth_to_pseudocolor_rgb(
                input_depth,
                max_depth_mm=args.max_depth_mm,
                colormap=args.colormap,
                output_width=args.input_width,
                output_height=args.input_height,
                interpolation=args.resize_interpolation,
            )
            timestamp_ms = frame_index * 33
            result = backend.detect(model_rgb, timestamp_ms)

            frame_index += 1
            if args.print_every > 0 and frame_index % args.print_every == 0:
                print_result(frame, result, args, range_depth)
            if jsonl_file is not None:
                jsonl_file.write(json.dumps(result_to_record(frame, result, timestamp_ms, range_depth, args), ensure_ascii=True) + "\n")
                jsonl_file.flush()

            last_visualization = build_visualization(frame, range_depth, model_rgb, result, segmentation, fps, args)
            if not args.headless:
                cv2.imshow("HM-LD1 depth hand landmarks", last_visualization)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            if args.max_frames > 0 and frame_index >= args.max_frames:
                break
    finally:
        backend.close()
        if args.snapshot_path and last_visualization is not None:
            cv2.imwrite(args.snapshot_path, last_visualization)
        if jsonl_file is not None:
            jsonl_file.close()
        if args.input_bin and input_stream is not None:
            input_stream.close()
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

