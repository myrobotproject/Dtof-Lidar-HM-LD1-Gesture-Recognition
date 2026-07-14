import cv2
import numpy as np


INTERPOLATION_MODES = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
}


def depth_to_pseudocolor_rgb(depth, *, max_depth_mm, colormap, output_width, output_height, interpolation):
    valid = depth > 0
    gray = np.zeros(depth.shape, dtype=np.uint8)
    max_depth = max(float(max_depth_mm), 1.0)

    if np.any(valid):
        normalized = 1.0 - np.clip(depth.astype(np.float32) / max_depth, 0.0, 1.0)
        gray[valid] = np.clip(normalized[valid] * 255.0, 0, 255).astype(np.uint8)

    if colormap == "turbo":
        bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        bgr[~valid] = 0
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif colormap == "gray":
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
    elif colormap == "silhouette":
        mask = valid.astype(np.uint8) * 255
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
        rgb = np.repeat(mask[:, :, None], 3, axis=2)
    else:
        raise ValueError(f"Unsupported colormap mode: {colormap}")

    interpolation_flag = INTERPOLATION_MODES[interpolation]
    return cv2.resize(rgb, (output_width, output_height), interpolation=interpolation_flag)

