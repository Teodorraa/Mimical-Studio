"""Recognize the open-hand family signs from their thumb placement."""

import numpy as np


def recognize_parent_sign(sequence):
    # Require evidence from multiple captured frames, not interpolated frames alone.
    if sequence["usable_frame_count"] < 6:
        return None
    frames = sequence["frames"]
    votes = {"mother": 0, "father": 0}
    fingers = np.array([[5, 6, 8], [9, 10, 12], [13, 14, 16], [17, 18, 20]])
    for frame in frames:
        hand = np.asarray(frame["hand_landmarks"])
        anchors = frame["anchors"]
        chin = np.asarray(anchors["chin"][:2])
        forehead = np.asarray(anchors["forehead"][:2])
        face_axis = chin - forehead
        face_height = np.linalg.norm(face_axis)
        if face_height < 0.04:
            continue

        lengths = np.linalg.norm(hand[fingers] - hand[0], axis=2)
        extended = lengths[:, 2] > 1.19 * lengths[:, 1]
        if not extended[-1] or np.count_nonzero(extended) < 3:
            continue
        palm_width = max(np.linalg.norm(hand[5, :2] - hand[17, :2]), 0.001)
        spread = np.linalg.norm(hand[8, :2] - hand[20, :2]) / palm_width
        if not 1.25 <= spread <= 3.0:
            continue

        # Express thumb placement in units of face height for different framing.
        thumb = hand[4, :2]
        if np.linalg.norm(thumb - chin) < 0.24 * face_height:
            votes["mother"] += 1
        elif np.linalg.norm(thumb - forehead) < 0.30 * face_height:
            votes["father"] += 1

    sign = max(votes, key=votes.get)
    hits = votes[sign]
    other_hits = sum(votes.values()) - hits
    if hits < max(5, 0.23 * len(frames)) or hits < 3 * other_hits:
        return None
    return sign
