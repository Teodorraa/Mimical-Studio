"""Nearest reference handshape, independent of the prompted letter."""

from functools import lru_cache
from pathlib import Path

import numpy as np


def hand_descriptor(landmarks, size):
    width, height = size
    points = np.asarray([[p.x, p.y * height / width, p.z] for p in landmarks], dtype=np.float32)
    points -= points[0].copy()
    scale = max(float(np.linalg.norm(points[9])), 1e-6)
    return points / scale


@lru_cache(maxsize=1)
def _references():
    path = Path(__file__).with_name("alphabet_references.npz")
    with np.load(path, allow_pickle=False) as data:
        return data["labels"], data["hands"]


def rank_handshapes(landmarks, size):
    labels, reference = _references()
    hand = hand_descriptor(landmarks, size)
    mirrored = hand.copy()
    mirrored[:, 0] *= -1
    # Rotation carries information (e.g. K/P), so preserve camera orientation.
    distances = np.minimum(
        np.linalg.norm(reference - hand, axis=2).mean(axis=1),
        np.linalg.norm(reference - mirrored, axis=2).mean(axis=1),
    )
    return sorted((float(distances[labels == label].min()), str(label)) for label in np.unique(labels))


def reference_prediction(landmarks, size):
    ranks = rank_handshapes(landmarks, size)
    best, letter = ranks[0]
    if best > 0.24 or ranks[1][0] - best < 0.035:
        return None
    top = [{"letter": name, "confidence": round(100 * np.exp(-distance), 1)}
           for distance, name in ranks[:3]]
    return {"predicted_letter": letter, "confidence": top[0]["confidence"],
            "top_predictions": top, "analysis": {"summary": "reference_handshape",
            "classifier": "nearest_hand_landmarks", "distance": round(best, 4)}}
