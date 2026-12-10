"""Independent ASL Citizen word predictions for evaluation on Mimical clips."""

from functools import lru_cache
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from django.conf import settings
from torch.nn import functional as F

from ..mediapipe_utils import open_video_capture
from .pytorch_i3d import InceptionI3d
from .word_pose import articulation_descriptor, face_hand_descriptor, pose_descriptor


@lru_cache(maxsize=1)
def _load_checkpoint():
    folder = Path(settings.BASE_DIR).parent / "data/models/asl_citizen_i3d"
    labels = (folder / "glosses.txt").read_text().splitlines()
    if len(labels) != 2731 or labels != sorted(set(labels)):
        raise ValueError("Expected the 2,731 sorted ASL Citizen training glosses.")
    model = InceptionI3d(len(labels), in_channels=3)
    model.load_state_dict(torch.load(folder / "ASL_citizen_I3D_weights.pt",
                                     map_location="cpu", weights_only=True))
    return model.eval(), labels


def _clip_tensor(capture, signing_window=None):
    # Follow the released evaluation sampler, using deterministic end padding.
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    window_start = 0
    if signing_window:
        window_start, end = signing_window
        count = end - window_start
    stride = 3 if count >= 160 else 2 if count >= 96 else 1
    start = int(np.clip((count - 64 * stride) // 2, 0, {1: 64, 2: 96, 3: 160}[stride]))
    images = []
    capture.set(cv2.CAP_PROP_POS_FRAMES, window_start + start)
    read_count = 64 * stride
    if signing_window:
        read_count = min(read_count, count - start)
    for offset in range(read_count):
        success, bgr = capture.read()
        if not success:
            break
        if offset % stride:
            continue
        height, width = bgr.shape[:2]
        if min(height, width) < 226:
            scale = 226 / min(height, width)
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale)
        if max(height, width) > 256:
            bgr = cv2.resize(bgr, (256, 256))
        h, w = bgr.shape[:2]
        y, x = round((h - 224) / 2), round((w - 224) / 2)
        images.append(bgr[y:y + 224, x:x + 224])
    if not images:
        raise ValueError("No readable frames for ASL Citizen inference.")
    images.extend([images[-1]] * (64 - len(images)))
    pixels = torch.from_numpy(np.stack(images)).permute(3, 0, 1, 2).float()
    return pixels.div_(127.5).sub_(1).unsqueeze(0)


@torch.inference_mode()
def predict_video(source):
    model, labels = _load_checkpoint()
    with open_video_capture(source) as capture:
        clip = _clip_tensor(capture)
    logits = model(clip)
    pooled = F.interpolate(logits, size=64, mode="linear", align_corners=False).amax(dim=2)
    scores, indices = pooled.softmax(dim=1)[0].topk(3)
    return [
        {"gloss": labels[index], "confidence": round(float(score) * 100, 2)}
        for score, index in zip(scores.tolist(), indices.tolist())
    ]


@torch.inference_mode()
def _word_features(source, signing_window=None):
    model, _ = _load_checkpoint()
    with open_video_capture(source) as capture:
        clip = _clip_tensor(capture, signing_window)
    return model.extract_features(clip)


def word_embedding(source):
    return _word_features(source).mean(dim=(2, 3, 4))[0].numpy()


def _unit_vectors(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-6)


def _fit_examples(features, labels, classes):
    center = features.mean(axis=0)
    vectors = _unit_vectors(features - center)
    targets = (labels[:, None] == classes).astype(np.float64)
    kernel = vectors @ vectors.T + 0.5 * np.eye(len(vectors))
    weights = vectors.T @ np.linalg.solve(kernel, targets)
    return center, vectors, labels, weights


def _example_scores(feature, fitted, classes):
    center, vectors, labels, weights = fitted
    query = _unit_vectors(feature - center)
    similarities = vectors @ query
    nearest = np.array([similarities[labels == label].max(initial=-1.0) for label in classes])
    return query @ weights + 0.5 * nearest, nearest


def _gloss_indices(classes, glosses):
    by_label = {}
    for index, gloss in enumerate(glosses):
        label = re.sub(r"[\s_-]|\d+$", "", gloss.lower())
        # The curriculum calls ASL Citizen's FINISH gloss "finished".
        if label == "finish":
            label = "finished"
        by_label.setdefault(label, []).append(index)
    return [by_label.get(label.replace("_", ""), []) for label in classes]


@lru_cache(maxsize=1)
def _word_examples(path, modified):
    with np.load(path, allow_pickle=False) as examples:
        labels = examples["labels"]
        classes = np.unique(labels)
        appearance = _fit_examples(examples["features"], labels, classes)
        poses, pose_labels, articulation, articulation_labels = [], [], [], []
        face_hands, face_labels = [], []

        def add_pose(sequence, label):
            descriptor = pose_descriptor(sequence)
            if descriptor is not None:
                poses.append(descriptor)
                pose_labels.append(label)
            detail = articulation_descriptor(sequence)
            if detail is not None:
                articulation.append(detail)
                articulation_labels.append(label)
            face_hand = face_hand_descriptor(sequence)
            if face_hand is not None:
                face_hands.append(face_hand)
                face_labels.append(label)

        for index, label in enumerate(labels):
            key = f"form_{index}"
            if key in examples:
                add_pose(json.loads(examples[key].tobytes()), label)
        templates = Path(__file__).resolve().parents[1] / "templates_landmarks"
        for label in classes:
            template = templates / f"{label}.json"
            if template.is_file():
                add_pose(json.loads(template.read_text()), label)
        pose = _fit_examples(np.stack(poses), np.array(pose_labels), classes) if poses else None
        detail_model = _fit_examples(np.stack(articulation), np.array(articulation_labels), classes) if articulation else None
        face_model = _fit_examples(np.stack(face_hands), np.array(face_labels), classes) if face_hands else None
    _, glosses = _load_checkpoint()
    gloss_indices = _gloss_indices(classes, glosses)
    return classes, appearance, pose, gloss_indices, detail_model, face_model


@torch.inference_mode()
def rank_word_examples(source, path, sequence):
    classes, appearance, pose, gloss_indices, detail_model, face_model = _word_examples(path, path.stat().st_mtime_ns)
    model, _ = _load_checkpoint()
    features = _word_features(source, sequence.get("signing_window"))
    scores, nearest = _example_scores(features.mean(dim=(2, 3, 4))[0].numpy(), appearance, classes)

    # Gloss variants share a vocabulary label. Unmapped words use exemplar evidence alone.
    logits = model.logits(features).amax(dim=(2, 3, 4))[0].numpy()
    baseline = np.median(logits)
    prior = np.array([logits[indices].max() - baseline if indices else 0.0 for indices in gloss_indices])
    scores += 0.05 * prior
    descriptor = pose_descriptor(sequence)
    if pose is not None and descriptor is not None:
        motion_scores, _ = _example_scores(descriptor, pose, classes)
        scores += motion_scores
    order = np.argsort(scores)[::-1]
    if len(order) < 2:
        return []
    first, second = order[:2]
    if nearest[first] < 0.30 or scores[first] - scores[second] < 0.15:
        detail = articulation_descriptor(sequence)
        detail_agrees = False
        if detail is not None and detail_model is not None:
            detail_scores, detail_nearest = _example_scores(detail, detail_model, classes)
            detail_agrees = (
                first == detail_scores.argmax() and nearest[first] >= 0.25 and detail_nearest[first] >= 0.50
                and detail_scores[first] - np.partition(detail_scores, -2)[-2] >= 0.10
            )
        if not detail_agrees:
            face_hand = face_hand_descriptor(sequence)
            if face_hand is None or face_model is None:
                return []
            face_scores, face_nearest = _example_scores(face_hand, face_model, classes)
            fused = scores + 0.65 * face_scores
            if (first != face_scores.argmax() or nearest[first] < 0.27 or face_nearest[first] < 0.65
                    or face_scores[first] - np.partition(face_scores, -2)[-2] < 0.08
                    or fused[first] - np.max(np.delete(fused, first)) < 0.15):
                return []
    return [{"sign": str(classes[first]), "score": round(float(100 * nearest[first]), 1)}]


def example_form(source):
    """Extract a bounded sample for comparing how the recognized sign was formed."""
    from ..mediapipe_utils import HolisticSequenceExtractor
    with open_video_capture(source) as capture:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            return None
        frames = []
        for index in np.linspace(0, count - 1, min(30, count), dtype=int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, bgr = capture.read()
            if ok:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    extractor = HolisticSequenceExtractor()
    try:
        sequence = extractor.extract_from_frames(frames)
    finally:
        extractor.close()
    return sequence if sequence["usable_frame_count"] >= 8 else None
