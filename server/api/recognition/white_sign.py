"""Check the chest-level handshape transition used in WHITE practice."""

import numpy as np


def white_gesture(sequence):
    """Return True for a full pull, False for a selective pinch, or None if unclear."""
    frames = sequence["frames"]
    usable = sequence["usable_frame_count"]
    if min(usable, len(frames)) < 8 or sequence.get("secondary_usable_frame_count", 0) > usable / 2:
        return None

    # Downsampling can repeat measurements. Space the phases by captured frames.
    sample_count = min(usable, len(frames))
    frames = [frames[i] for i in np.rint(np.linspace(0, len(frames) - 1, sample_count)).astype(int)]
    hand = np.asarray([frame["hand_landmarks"] for frame in frames])
    anchors = [frame["anchors"] for frame in frames]
    shoulders = np.asarray([a["shoulder_center"][:2] for a in anchors])
    span = np.linalg.norm(np.asarray([a["left_shoulder"][:2] for a in anchors])
                          - np.asarray([a["right_shoulder"][:2] for a in anchors]), axis=1)
    if np.any(span < 0.05):
        return None
    fingers = [8, 12, 16, 20]
    palm = np.maximum(np.linalg.norm(hand[:, 9] - hand[:, 0], axis=1), 1e-5)
    gaps = np.linalg.norm(hand[:, fingers] - hand[:, 4:5], axis=2) / palm[:, None]
    lengths = np.linalg.norm(hand - hand[:, :1], axis=2)
    extension = lengths[:, fingers] / np.maximum(lengths[:, [5, 9, 13, 17]], 1e-5)
    position = (hand[:, 9, :2] - shoulders) / span[:, None]
    wrist = (hand[:, 0, :2] - shoulders) / span[:, None]
    near_chest = (abs(position[:, 0]) < 0.4) & (position[:, 1] > -0.05) & (position[:, 1] < 0.85)
    open_hand = ((np.median(gaps, axis=1) > 1.3)
                 & (extension.min(axis=1) > 1.25) & (np.median(extension, axis=1) > 1.6))
    gathered = (gaps.max(axis=1) < 0.95) & (np.median(gaps, axis=1) < 0.70)

    # Require consecutive measurements at each end, in signing order.
    at_chest = near_chest & open_hand
    starts = np.flatnonzero(at_chest[:-1] & at_chest[1:])
    ends = np.flatnonzero(gathered[:-1] & gathered[1:])
    for start in starts:
        later = ends[(ends >= start + 2) & (position[ends, 1] < 1.15) & (position[ends, 1] > -0.15)]
        closing = (gaps[start] - gaps[later]).min(axis=1) > 0.25
        chest = np.array([0, 0.35])  # Upper chest in shoulder-span units.
        travel = np.linalg.norm(wrist[later] - chest, axis=1) - np.linalg.norm(wrist[start] - chest)
        # A pull toward the camera can enlarge the palm with little sideways travel.
        approaching = palm[later] / span[later] > 1.12 * palm[start] / span[start]
        if np.any(closing & ((travel > 0.10) | approaching)):
            return True

    # A selective pinch can resemble WHITE in appearance. Only veto when the
    # outer fingers are already gathered as the index starts its closing motion.
    selective = near_chest & (gaps[:, 0] > 1.05) & (gaps[:, 1:].max(axis=1) < 0.90)
    pinches = np.flatnonzero(selective[:-1] & selective[1:])
    if not starts.size and pinches.size and np.any(ends > pinches[0] + 1):
        return False
    return None
