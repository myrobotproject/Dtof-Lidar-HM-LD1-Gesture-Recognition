from dataclasses import dataclass

import numpy as np


LANDMARK_NAMES = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)


@dataclass
class Landmark:
    x: float
    y: float
    z: float


@dataclass
class HandLandmarks:
    handedness: str
    handedness_score: float
    landmarks: list[Landmark]
    world_landmarks: list[Landmark]


@dataclass
class LandmarkResult:
    hands: list[HandLandmarks]


class BaseLandmarkBackend:
    name = "base"

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> LandmarkResult:
        raise NotImplementedError

    def close(self):
        pass


class MediaPipeHandLandmarkerBackend(BaseLandmarkBackend):
    name = "mediapipe"

    def __init__(
        self,
        model_path,
        *,
        num_hands=1,
        min_detection_confidence=0.1,
        min_presence_confidence=0.1,
        min_tracking_confidence=0.1,
    ):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self._mp = mp
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    @staticmethod
    def _category_text(categories):
        if not categories:
            return "unknown", 0.0
        category = categories[0]
        return category.category_name, float(category.score)

    @staticmethod
    def _convert_landmarks(landmarks):
        return [Landmark(float(item.x), float(item.y), float(item.z)) for item in landmarks]

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> LandmarkResult:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        hands = []
        for hand_index, hand_landmarks in enumerate(result.hand_landmarks):
            handedness = "unknown"
            handedness_score = 0.0
            if hand_index < len(result.handedness):
                handedness, handedness_score = self._category_text(result.handedness[hand_index])

            world_landmarks = []
            if hand_index < len(result.hand_world_landmarks):
                world_landmarks = self._convert_landmarks(result.hand_world_landmarks[hand_index])

            hands.append(
                HandLandmarks(
                    handedness=handedness,
                    handedness_score=handedness_score,
                    landmarks=self._convert_landmarks(hand_landmarks),
                    world_landmarks=world_landmarks,
                )
            )
        return LandmarkResult(hands=hands)

    def close(self):
        self._landmarker.close()


def create_backend(args):
    if args.backend == "mediapipe":
        return MediaPipeHandLandmarkerBackend(
            args.model,
            num_hands=args.num_hands,
            min_detection_confidence=args.min_hand_detection_confidence,
            min_presence_confidence=args.min_hand_presence_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )
    raise ValueError(f"Unsupported landmark backend: {args.backend}")

