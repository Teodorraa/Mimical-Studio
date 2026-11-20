from __future__ import annotations

from typing import Any

import numpy as np


def detect_with_optional_foreground_isolation(mp, detector, frame: np.ndarray):
    original_result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame))
    segmentation_mask = extract_segmentation_mask(original_result)
    if segmentation_mask is None:
        return original_result

    isolated_frame = apply_foreground_mask(frame, segmentation_mask)
    if isolated_frame is None:
        return original_result

    refined_result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=isolated_frame))
    if _result_score(refined_result) >= _result_score(original_result):
        return refined_result
    return original_result


def extract_segmentation_mask(result) -> np.ndarray | None:
    mask = getattr(result, "segmentation_mask", None)
    if mask is None:
        return None

    try:
        mask_array = np.array(mask.numpy_view(), dtype=np.float32)
    except Exception:
        try:
            mask_array = np.array(mask, dtype=np.float32)
        except Exception:
            return None

    if mask_array.ndim == 3:
        mask_array = np.squeeze(mask_array, axis=-1)
    if mask_array.ndim != 2:
        return None
    return np.clip(mask_array, 0.0, 1.0)


def apply_foreground_mask(
    frame: np.ndarray,
    segmentation_mask: np.ndarray,
    *,
    threshold: float = 0.12,
) -> np.ndarray | None:
    if frame.ndim != 3 or frame.shape[:2] != segmentation_mask.shape:
        return None

    active_pixels = segmentation_mask >= threshold
    if float(np.mean(active_pixels)) < 0.01:
        return None

    soft_mask = np.clip((segmentation_mask - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    foreground = frame.astype(np.float32) * soft_mask[..., None]
    blurred_background = _build_blurred_background(frame).astype(np.float32) * (1.0 - soft_mask[..., None])
    composited = foreground + blurred_background
    return np.clip(composited, 0.0, 255.0).astype(np.uint8)


def _result_score(result: Any) -> tuple[float, int, int]:
    left_hand = getattr(result, "left_hand_landmarks", None) or []
    right_hand = getattr(result, "right_hand_landmarks", None) or []
    pose_landmarks = getattr(result, "pose_landmarks", None) or []
    face_landmarks = getattr(result, "face_landmarks", None) or []

    left_area = _bbox_area(left_hand)
    right_area = _bbox_area(right_hand)
    total_hand_area = left_area + right_area
    hand_count = int(bool(left_hand)) + int(bool(right_hand))
    anchor_count = int(bool(pose_landmarks)) + int(bool(face_landmarks))
    return total_hand_area, hand_count, anchor_count


def _bbox_area(landmarks) -> float:
    if not landmarks:
        return 0.0

    coords = np.array(
        [[float(getattr(landmark, "x", 0.0)), float(getattr(landmark, "y", 0.0))] for landmark in landmarks],
        dtype=np.float32,
    )
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    width, height = maxs - mins
    return float(width * height)


def _build_blurred_background(frame: np.ndarray) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        return (frame.astype(np.float32) * 0.35).astype(np.uint8)

    height, width = frame.shape[:2]
    kernel_width = max(15, ((width // 18) | 1))
    kernel_height = max(15, ((height // 18) | 1))
    return cv2.GaussianBlur(frame, (kernel_width, kernel_height), sigmaX=0, sigmaY=0)
