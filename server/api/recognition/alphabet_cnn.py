from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from django.conf import settings

from .exceptions import RecognitionDependencyError


@dataclass
class AlphabetCNNPrediction:
    predicted_letter: str | None
    confidence: float
    top_predictions: list[dict[str, float | str]]
    analysis: dict[str, Any]


class AlphabetCNNPredictor:
    summary = "cnn"

    def __init__(self, model_dir: Path, min_confidence: float = 0.35):
        self.model_dir = model_dir
        self.min_confidence = min_confidence
        self._processor = None
        self._model = None
        self._torch = None

    @property
    def is_available(self) -> bool:
        return all(
            (self.model_dir / name).is_file()
            for name in ("config.json", "preprocessor_config.json", "model.safetensors")
        )

    def predict(self, image, landmarks=None, top_k: int = 3) -> AlphabetCNNPrediction:
        self._ensure_loaded()

        crop, crop_box = self._crop_to_hand(image, landmarks)
        inputs = self._processor(images=crop, return_tensors="pt")

        with self._torch.no_grad():
            logits = self._image_logits(inputs, landmarks, image.size)
            probabilities = self._torch.softmax(logits, dim=1)[0].cpu().numpy()

        ranked_indices = list(np.argsort(probabilities)[::-1][:top_k])
        top_predictions = [
            {
                "letter": self._label_for_index(index),
                "confidence": round(float(probabilities[index]) * 100.0, 1),
            }
            for index in ranked_indices
        ]

        best = top_predictions[0] if top_predictions else {"letter": None, "confidence": 0.0}
        confidence = float(best["confidence"])
        predicted_letter = str(best["letter"]) if confidence >= self.min_confidence * 100.0 else None

        if predicted_letter in {"j", "z"}:
            predicted_letter = None

        return AlphabetCNNPrediction(
            predicted_letter=predicted_letter,
            confidence=round(confidence if predicted_letter else 0.0, 1),
            top_predictions=top_predictions,
            analysis={
                "summary": self.summary,
                "classifier": self.classifier_name,
                "crop_box": crop_box,
                "min_confidence": round(self.min_confidence * 100.0, 1),
            },
        )

    @property
    def classifier_name(self):
        return self._model.config.model_type

    def _image_logits(self, inputs, landmarks, size):
        return self._logits(inputs)

    def _logits(self, inputs):
        return self._model(**inputs).logits

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None and self._torch is not None:
            return

        if not self.is_available:
            raise RecognitionDependencyError(
                f"Alphabet CNN model was not found at {self.model_dir}."
            )

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise RecognitionDependencyError(
                "Install torch and transformers to use the alphabet CNN classifier."
            ) from exc

        self._torch = torch
        self._processor = AutoImageProcessor.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self._model = AutoModelForImageClassification.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self._model.eval()

    def _label_for_index(self, index: int) -> str:
        label = self._model.config.id2label.get(int(index), str(index))
        return str(label).strip().lower()

    def _crop_to_hand(self, image, landmarks):
        if not landmarks or len(landmarks) < 21:
            return image, None

        width, height = image.size
        coords = np.array(
            [
                [
                    float(getattr(landmark, "x", 0.0)) * width,
                    float(getattr(landmark, "y", 0.0)) * height,
                ]
                for landmark in landmarks[:21]
            ],
            dtype=np.float32,
        )

        if not np.isfinite(coords).all():
            return image, None

        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        box_width, box_height = maxs - mins
        span = max(float(max(box_width, box_height)), 1.0)
        margin = span * float(os.getenv("ASL_ALPHABET_CNN_CROP_MARGIN", "0.45"))

        left = max(int(mins[0] - margin), 0)
        top = max(int(mins[1] - margin), 0)
        right = min(int(maxs[0] + margin), width)
        bottom = min(int(maxs[1] + margin), height)

        if right <= left or bottom <= top:
            return image, None

        return image.crop((left, top, right, bottom)), [left, top, right, bottom]


def _default_model_dir() -> Path:
    return Path(
        os.getenv(
            "ASL_ALPHABET_CNN_MODEL_DIR",
            Path(settings.BASE_DIR).parent / "data" / "models" / "asl_model",
        )
    )


@lru_cache(maxsize=1)
def get_alphabet_cnn_predictor() -> AlphabetCNNPredictor:
    return AlphabetCNNPredictor(
        model_dir=_default_model_dir(),
        min_confidence=float(os.getenv("ASL_ALPHABET_CNN_MIN_CONFIDENCE", "0.35")),
    )
