import logging
from functools import lru_cache

import numpy as np

from .exceptions import RecognitionDependencyError
from .mediapipe_utils import get_holistic_task_path

logger = logging.getLogger(__name__)

def _bbox_area_for_landmarks(landmarks):
    if not landmarks:
        return 0.0
    coords = np.array([[float(landmark.x), float(landmark.y)] for landmark in landmarks], dtype=np.float32)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    width, height = maxs - mins
    return float(width * height)


def _choose_primary_hand_landmarks(left_hand_landmarks, right_hand_landmarks):
    left_hand_landmarks = left_hand_landmarks or []
    right_hand_landmarks = right_hand_landmarks or []

    if left_hand_landmarks and right_hand_landmarks:
        return (
            left_hand_landmarks
            if _bbox_area_for_landmarks(left_hand_landmarks) >= _bbox_area_for_landmarks(right_hand_landmarks)
            else right_hand_landmarks
        )
    if left_hand_landmarks:
        return left_hand_landmarks
    if right_hand_landmarks:
        return right_hand_landmarks
    return None


@lru_cache(maxsize=1)
def _get_tasks_holistic_detector():
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RecognitionDependencyError(
            "MediaPipe dependencies are missing. Install mediapipe in your backend environment."
        ) from exc

    task_path = get_holistic_task_path()
    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(task_path),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )
    return mp, vision.HolisticLandmarker.create_from_options(options)


def detect_hand_landmarks(pil_image):
    """
    Detect 21 hand landmarks and return the primary hand, or None if no hand was found.
    """
    img_np = np.array(pil_image)

    hand_task = get_holistic_task_path().with_name("hand_landmarker.task")
    if hand_task.is_file():
        import mediapipe as mp
        result = _get_hand_detector(str(hand_task)).detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_np))
        )
        if result.hand_landmarks:
            return max(result.hand_landmarks, key=_bbox_area_for_landmarks)

    try:
        mp, detector = _get_tasks_holistic_detector()
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np))
        return _choose_primary_hand_landmarks(
            getattr(result, "left_hand_landmarks", None),
            getattr(result, "right_hand_landmarks", None),
        )
    except RecognitionDependencyError:
        raise
    except Exception as exc:
        logger.warning("Falling back to legacy MediaPipe Hands API: %s", exc)

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RecognitionDependencyError(
            "MediaPipe dependencies are missing. Install mediapipe in your backend environment."
        ) from exc

    hands_api = getattr(getattr(mp, "solutions", None), "hands", None)
    if hands_api is None:
        raise RecognitionDependencyError(
            "The installed mediapipe package does not expose either the Tasks API or mp.solutions.hands."
        )

    with hands_api.Hands(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as detector:
        result = detector.process(img_np)

    if getattr(result, "multi_hand_landmarks", None):
        return result.multi_hand_landmarks[0].landmark
    return None


@lru_cache(maxsize=1)
def _get_hand_detector(path):
    from mediapipe.tasks.python import BaseOptions, vision
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=path), num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)
