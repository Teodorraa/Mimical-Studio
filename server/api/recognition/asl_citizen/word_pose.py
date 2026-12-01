"""Describe handshape and movement relative to the signer's face and shoulders."""

import numpy as np


def pose_descriptor(sequence):
    frames = sequence["frames"]
    if len(frames) < 4 or sequence.get("usable_frame_count", len(frames)) < 4:
        return None
    features = []
    for frame in frames:
        hand = np.asarray(frame["hand_landmarks"])[:, :2]
        palm = max(np.linalg.norm(hand[9] - hand[0]), np.linalg.norm(hand[17] - hand[5]), 0.015)
        shape = (hand - hand[0]) / palm
        direction = -1 if frame["handedness"] == "left" else 1
        shape[:, 0] *= direction
        anchors = frame["anchors"]
        shoulder = np.asarray(anchors["shoulder_center"])[:2]
        nose = np.asarray(anchors["nose"])[:2]
        scale = max(np.linalg.norm(shoulder - nose), 0.06)
        location = (hand[9] - nose) / scale
        location[0] *= direction
        secondary = frame.get("secondary_hand_landmarks")
        spacing = (np.asarray(secondary)[9, :2] - hand[9]) / scale if secondary else np.zeros(2)
        spacing[0] *= direction
        features.append(np.r_[shape.ravel(), 3 * location, 1.5 * spacing, 2 * bool(secondary)])
    features = np.clip(features, -8, 8)
    # Pool consecutive intervals to tolerate small differences in signing speed.
    chunks = np.array_split(features, 4)
    return np.concatenate([chunk.mean(0) for chunk in chunks]).astype(np.float32)


def articulation_descriptor(sequence):
    """Finger bends, fingertip contacts and wrist travel over the sign."""
    if sequence.get("usable_frame_count", 0) < 8:
        return None
    rows = []
    tips = np.array([4, 8, 12, 16, 20])
    fingers = np.arange(1, 21).reshape(5, 4)
    pairs = np.triu_indices(5, 1)
    for frame in sequence["frames"]:
        points = np.asarray(frame["hand_landmarks"], dtype=np.float32)
        bones = np.diff(points[fingers], axis=1)
        bones /= np.maximum(np.linalg.norm(bones, axis=2, keepdims=True), 1e-5)
        bends = (bones[:, 1:] * bones[:, :-1]).sum(axis=2)
        scale = max(np.linalg.norm(points[9] - points[0]), 1e-4)
        distances = np.linalg.norm(points[tips[pairs[0]]] - points[tips[pairs[1]]], axis=1) / scale
        anchors = frame["anchors"]
        location = (points[0, :2] - anchors["nose"][:2]) / max(frame["scale_hint"], 1e-4)
        if frame["handedness"] == "left":
            location[0] *= -1
        rows.append(np.r_[bends.ravel(), distances, location, float("secondary_hand_landmarks" in frame)])
    if len(rows) < 4:
        return None
    values = np.clip(rows, -5, 5)
    return np.concatenate([np.median(chunk, axis=0) for chunk in np.array_split(values, 4)] +
                          [np.ptp(values, axis=0)]).astype(np.float32)


def face_hand_descriptor(sequence):
    """Track fingertip positions in a coordinate system attached to the face."""
    rows = []
    if sequence.get("usable_frame_count", 0) < 8:
        return None
    for frame in sequence["frames"]:
        anchors = frame["anchors"]
        forehead, mouth, chin = (np.asarray(anchors[name]) for name in ("forehead", "mouth", "chin"))
        vertical = chin[:2] - forehead[:2]
        height = np.linalg.norm(vertical)
        # Older examples lack a tracking flag. Identical depth at forehead
        # and chin indicates the pose-estimated anchors in those records.
        tracked = frame.get("face_tracked")
        if height < 0.04 or tracked is False or (tracked is None and abs(chin[2] - forehead[2]) < 1e-6):
            continue
        vertical /= height
        horizontal = np.array([vertical[1], -vertical[0]])
        if frame["handedness"] == "left":
            horizontal *= -1
        hand = np.asarray(frame["hand_landmarks"])
        offsets = (hand[[0, 4, 8, 12, 16, 20], :2] - mouth[:2]) / height
        rows.append(np.column_stack((offsets @ horizontal, offsets @ vertical)).ravel())
    if len(rows) < max(6, len(sequence["frames"]) / 2):
        return None
    values = np.clip(rows, -6, 6)
    return np.concatenate([chunk.mean(0) for chunk in np.array_split(values, 4)]).astype(np.float32)
