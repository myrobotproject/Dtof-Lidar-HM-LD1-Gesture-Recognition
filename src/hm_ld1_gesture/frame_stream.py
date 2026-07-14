import struct
from dataclasses import dataclass

import cv2
import numpy as np


MAGIC = b"HMF1"
HEADER_STRUCT = struct.Struct("<4sQQIIIIIHH")
DEPTH_WIDTH = 40
DEPTH_HEIGHT = 30
POINT_COUNT = DEPTH_WIDTH * DEPTH_HEIGHT
DEPTH_BYTES = POINT_COUNT * np.dtype(np.uint16).itemsize
CONFIDENCE_BYTES = POINT_COUNT * np.dtype(np.uint16).itemsize
POINT_BYTES = POINT_COUNT * 3 * np.dtype(np.float32).itemsize
RECORD_PAYLOAD_BYTES = DEPTH_BYTES + CONFIDENCE_BYTES + POINT_BYTES


@dataclass
class Frame:
    seq: int
    host_ns: int
    width: int
    height: int
    valid_count: int
    point_count: int
    flags: int
    depth_min: int
    depth_max: int
    depth: np.ndarray
    confidence: np.ndarray
    points: np.ndarray


@dataclass
class Segmentation:
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    hand_depth: np.ndarray
    closest_mm: int
    area: int


def read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream):
    header = read_exact(stream, HEADER_STRUCT.size)
    if header is None:
        return None

    magic, seq, host_ns, width, height, valid_count, point_count, flags, depth_min, depth_max = HEADER_STRUCT.unpack(header)
    if magic != MAGIC:
        raise RuntimeError(f"Bad stream magic {magic!r}; streamer output is not aligned")
    if width != DEPTH_WIDTH or height != DEPTH_HEIGHT:
        raise RuntimeError(f"Unsupported frame size {width}x{height}; expected {DEPTH_WIDTH}x{DEPTH_HEIGHT}")

    payload = read_exact(stream, RECORD_PAYLOAD_BYTES)
    if payload is None:
        return None

    offset = 0
    depth = np.frombuffer(payload[offset:offset + DEPTH_BYTES], dtype=np.uint16).copy().reshape((DEPTH_HEIGHT, DEPTH_WIDTH))
    offset += DEPTH_BYTES
    confidence = np.frombuffer(payload[offset:offset + CONFIDENCE_BYTES], dtype=np.uint16).copy().reshape((DEPTH_HEIGHT, DEPTH_WIDTH))
    offset += CONFIDENCE_BYTES
    points = np.frombuffer(payload[offset:offset + POINT_BYTES], dtype=np.float32).copy().reshape((DEPTH_HEIGHT, DEPTH_WIDTH, 3))

    return Frame(
        seq=int(seq),
        host_ns=int(host_ns),
        width=int(width),
        height=int(height),
        valid_count=int(valid_count),
        point_count=int(point_count),
        flags=int(flags),
        depth_min=int(depth_min),
        depth_max=int(depth_max),
        depth=depth,
        confidence=confidence,
        points=points,
    )


def normalize_depth_units(frame: Frame) -> Frame:
    depth = frame.depth.astype(np.float32)
    points_z = frame.points[:, :, 2].astype(np.float32)
    point_valid = np.isfinite(points_z) & (points_z > 0)

    point_depth = None
    if point_valid.any():
        median_z = float(np.median(points_z[point_valid]))
        point_depth = points_z * 1000.0 if median_z < 10.0 else points_z
        point_depth[~point_valid] = 0

    depth_valid = depth > 0
    if depth_valid.any():
        median_depth = float(np.median(depth[depth_valid]))
        if median_depth < 10.0:
            depth = depth * 1000.0

    if point_depth is not None and np.count_nonzero(point_depth) >= max(1, np.count_nonzero(depth) // 2):
        metric = point_depth
    else:
        metric = depth

    metric = np.clip(metric, 0, 65535).astype(np.uint16)
    valid = metric > 0
    frame.depth = metric
    frame.valid_count = int(np.count_nonzero(valid))
    if valid.any():
        frame.depth_min = int(metric[valid].min())
        frame.depth_max = int(metric[valid].max())
    else:
        frame.depth_min = 0
        frame.depth_max = 0
    return frame


def range_filter_depth(depth, min_depth_mm, max_depth_mm):
    filtered = depth.copy()
    valid = filtered > 0
    if min_depth_mm > 0:
        valid &= filtered >= min_depth_mm
    if max_depth_mm > 0:
        valid &= filtered <= max_depth_mm
    filtered[~valid] = 0
    return filtered


def depth_stats(depth):
    valid = depth > 0
    if not np.any(valid):
        return 0, 0, 0
    values = depth[valid]
    return int(values.size), int(values.min()), int(values.max())


def segment_closest_component(depth, confidence, *, max_depth_mm, near_band_mm, min_pixels, roi_margin, exclusion_border, confidence_min, area_bias):
    valid = depth > 0
    if max_depth_mm > 0:
        valid &= depth <= max_depth_mm
    if confidence_min > 0 and np.any(confidence):
        valid &= confidence >= confidence_min

    border_x = max(0, int(round(depth.shape[1] * exclusion_border)))
    border_y = max(0, int(round(depth.shape[0] * exclusion_border)))
    roi = np.zeros_like(valid, dtype=bool)
    roi[
        border_y:depth.shape[0] - border_y if border_y else depth.shape[0],
        border_x:depth.shape[1] - border_x if border_x else depth.shape[1],
    ] = True
    valid &= roi

    if not np.any(valid):
        return None

    closest = int(np.min(depth[valid]))
    mask = valid & (depth <= closest + near_band_mm)
    if not np.any(mask):
        return None

    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best_label = 0
    best_score = None
    for label in range(1, labels_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_pixels:
            continue
        component_depth = depth[labels == label]
        component_depth = component_depth[component_depth > 0]
        if component_depth.size == 0:
            continue
        median_depth = float(np.median(component_depth))
        score = median_depth - area * area_bias
        if best_score is None or score < best_score:
            best_score = score
            best_label = label

    if best_label == 0:
        return None

    hand_mask = labels == best_label
    ys, xs = np.where(hand_mask)
    y0 = max(0, int(ys.min()) - roi_margin)
    y1 = min(depth.shape[0], int(ys.max()) + roi_margin + 1)
    x0 = max(0, int(xs.min()) - roi_margin)
    x1 = min(depth.shape[1], int(xs.max()) + roi_margin + 1)
    hand_depth = np.where(hand_mask, depth, 0)[y0:y1, x0:x1].copy()

    return Segmentation(
        mask=hand_mask,
        bbox=(x0, y0, x1, y1),
        hand_depth=hand_depth,
        closest_mm=closest,
        area=int(hand_mask.sum()),
    )

