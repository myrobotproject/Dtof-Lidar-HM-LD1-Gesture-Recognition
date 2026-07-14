import cv2
import numpy as np

from hm_ld1_gesture.backends import LANDMARK_NAMES
from hm_ld1_gesture.frame_stream import DEPTH_HEIGHT, DEPTH_WIDTH, POINT_COUNT, depth_stats
from hm_ld1_gesture.preprocess import depth_to_pseudocolor_rgb


FINGER_CONNECTIONS = (
    ("thumb", ((0, 1), (1, 2), (2, 3), (3, 4)), (0, 170, 255)),
    ("index", ((0, 5), (5, 6), (6, 7), (7, 8)), (0, 255, 120)),
    ("middle", ((0, 9), (9, 10), (10, 11), (11, 12)), (255, 220, 80)),
    ("ring", ((0, 13), (13, 14), (14, 15), (15, 16)), (255, 120, 255)),
    ("pinky", ((0, 17), (17, 18), (18, 19), (19, 20)), (120, 180, 255)),
)

PALM_CONNECTIONS = ((0, 5), (5, 9), (9, 13), (13, 17), (0, 17))
DISPLAY_LANDMARK_IDS = (0, 4, 8, 12, 16, 20)


def draw_text(image, text, origin, *, scale=0.55, color=(230, 230, 230), thickness=1):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def landmark_points(hand_landmarks, width, height):
    points = []
    for landmark in hand_landmarks:
        x = int(round(landmark.x * width))
        y = int(round(landmark.y * height))
        points.append((x, y))
    return points


def draw_colored_hand(points, image, *, draw_ids=False):
    for start, end in PALM_CONNECTIONS:
        if start < len(points) and end < len(points):
            cv2.line(image, points[start], points[end], (200, 200, 200), 2, cv2.LINE_AA)

    for _, connections, color in FINGER_CONNECTIONS:
        for start, end in connections:
            if start < len(points) and end < len(points):
                cv2.line(image, points[start], points[end], color, 3, cv2.LINE_AA)

    for idx, point in enumerate(points):
        cv2.circle(image, point, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, point, 2, (20, 20, 20), -1, cv2.LINE_AA)
        if draw_ids:
            cv2.putText(
                image,
                str(idx),
                (point[0] + 6, point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


def normalized_skeleton_points(hand_landmarks, width, height, margin=36):
    points = np.array([(landmark.x, landmark.y) for landmark in hand_landmarks], dtype=np.float32)
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    span_x = max(float(x_max - x_min), 1e-4)
    span_y = max(float(y_max - y_min), 1e-4)
    scale = min((width - 2 * margin) / span_x, (height - 2 * margin) / span_y)
    used_w = span_x * scale
    used_h = span_y * scale
    offset_x = (width - used_w) * 0.5
    offset_y = (height - used_h) * 0.5
    return [
        (int(round((x - x_min) * scale + offset_x)), int(round((y - y_min) * scale + offset_y)))
        for x, y in points
    ]


def draw_landmark_overlay(rgb, result):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = bgr.shape[:2]
    for hand in result.hands:
        draw_colored_hand(landmark_points(hand.landmarks, width, height), bgr)
    return bgr


def build_skeleton_panel(result, *, hide_landmark_ids=False, width=380, height=512):
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (55, 55, 55), 1)
    draw_text(panel, "Hand landmarks", (16, 30), color=(255, 255, 255))
    draw_text(panel, f"Hands: {len(result.hands)}", (16, 58), color=(0, 255, 0) if result.hands else (0, 180, 255))

    if result.hands:
        first = result.hands[0]
        draw_text(panel, f"{first.handedness}  {first.handedness_score:.2f}", (16, 84), color=(180, 220, 255))
    else:
        draw_text(panel, "unknown  0.00", (16, 84), color=(180, 220, 255))
        draw_text(panel, "No hand landmarks", (86, height // 2), color=(0, 180, 255))
        return panel

    skeleton_area_top = 112
    skeleton = panel[skeleton_area_top:height, :]
    points = normalized_skeleton_points(result.hands[0].landmarks, width, height - skeleton_area_top)
    draw_colored_hand(points, skeleton, draw_ids=not hide_landmark_ids)

    legend_y = height - 118
    for name, _, color in FINGER_CONNECTIONS:
        cv2.line(panel, (18, legend_y), (44, legend_y), color, 4, cv2.LINE_AA)
        draw_text(panel, name, (54, legend_y + 7), color=(230, 230, 230))
        legend_y += 22
    return panel


def build_visualization(frame, range_depth, model_rgb, result, segmentation, fps, args):
    overlay = draw_landmark_overlay(model_rgb, result)
    overlay_panel = np.zeros((512, 512, 3), dtype=np.uint8)
    overlay_h = min(512, int(round(512.0 * args.input_height / max(args.input_width, 1))))
    overlay = cv2.resize(overlay, (512, overlay_h), interpolation=cv2.INTER_LINEAR)
    y0 = (512 - overlay_h) // 2
    overlay_panel[y0:y0 + overlay_h, :] = overlay

    skeleton_panel = build_skeleton_panel(result, hide_landmark_ids=args.hide_landmark_ids)

    raw_rgb = depth_to_pseudocolor_rgb(
        range_depth,
        max_depth_mm=args.max_depth_mm,
        colormap=args.colormap,
        output_width=args.input_width,
        output_height=args.input_height,
        interpolation=args.resize_interpolation,
    )
    raw_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
    raw_bgr = cv2.resize(raw_bgr, (320, 240), interpolation=cv2.INTER_NEAREST)

    if segmentation is not None:
        x0, y0, x1, y1 = segmentation.bbox
        sx = 320.0 / DEPTH_WIDTH
        sy = 240.0 / DEPTH_HEIGHT
        cv2.rectangle(raw_bgr, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (0, 255, 255), 2)

    panel = np.zeros((512, 440, 3), dtype=np.uint8)
    panel[16:256, 60:380] = raw_bgr
    y = 282
    line_gap = 22
    color = (0, 255, 0) if result.hands else (0, 180, 255)
    in_range_count, range_min, range_max = depth_stats(range_depth)

    draw_text(panel, f"Frame: {frame.seq}  FPS: {fps:.1f}", (16, y), scale=0.5); y += line_gap
    draw_text(panel, f"Raw valid: {frame.valid_count}/{POINT_COUNT}", (16, y), scale=0.5); y += line_gap
    draw_text(panel, f"<= {args.max_depth_mm}mm: {in_range_count}/{POINT_COUNT}", (16, y), scale=0.5); y += line_gap
    draw_text(panel, f"Depth: {range_min}..{range_max} mm", (16, y), scale=0.5); y += line_gap
    draw_text(panel, f"Color: {args.colormap}", (16, y), scale=0.5); y += line_gap
    draw_text(panel, f"Input: {args.input_width}x{args.input_height}", (16, y), scale=0.5); y += line_gap
    draw_text(panel, f"Backend: {args.backend}", (16, y), scale=0.5); y += line_gap
    draw_text(panel, f"Crop: {args.crop_mode}", (16, y), scale=0.5); y += line_gap

    if segmentation is not None:
        draw_text(panel, f"ROI area: {segmentation.area} px", (16, y), scale=0.5); y += line_gap
    else:
        draw_text(panel, f"ROI: full <= {args.max_depth_mm}mm", (16, y), scale=0.5, color=(0, 180, 255)); y += line_gap

    draw_text(panel, f"Hands: {len(result.hands)}", (16, y), scale=0.5, color=color); y += line_gap

    if result.hands:
        for idx in DISPLAY_LANDMARK_IDS:
            if idx < len(result.hands[0].landmarks):
                if y > 492:
                    break
                landmark = result.hands[0].landmarks[idx]
                draw_text(
                    panel,
                    f"{idx:02d} {LANDMARK_NAMES[idx]}: {landmark.x:.2f},{landmark.y:.2f},{landmark.z:.2f}",
                    (16, y),
                    scale=0.48,
                    color=(220, 240, 255),
                )
                y += line_gap
    else:
        draw_text(panel, "No landmarks detected", (16, y), scale=0.5, color=(0, 180, 255))

    return np.hstack([overlay_panel, skeleton_panel, panel])

