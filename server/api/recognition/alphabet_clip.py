"""Local inference for the aalof CLIP vision encoder and trained A–Z linear head."""

import os
from functools import lru_cache
from pathlib import Path
from string import ascii_lowercase

from django.conf import settings

from .alphabet_cnn import AlphabetCNNPredictor
from .exceptions import RecognitionDependencyError


class AlphabetClipPredictor(AlphabetCNNPredictor):
    summary = "clip"

    @property
    def is_available(self):
        return all((self.model_dir / name).is_file() for name in (
            "config.json", "preprocessor_config.json", "pytorch_model.bin",
        ))

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

        config = CLIPVisionConfig.from_pretrained(self.model_dir, local_files_only=True)
        encoder = CLIPVisionModel(config)
        head = torch.nn.Linear(config.hidden_size, 26)
        checkpoint = torch.nn.ModuleDict({"model": encoder, "classifier": head})
        weights = torch.load(self.model_dir / "pytorch_model.bin", weights_only=True, map_location="cpu")
        # Transformers 5 flattens the vision_model submodule used in the released weights.
        weights = {key.replace("model.vision_model.", "model.", 1): value for key, value in weights.items()}
        checkpoint.load_state_dict(weights, strict=True)
        self._processor = CLIPImageProcessor.from_pretrained(self.model_dir, local_files_only=True)
        self._torch = torch
        self._model = checkpoint.eval()

    def _logits(self, inputs):
        features = self._model["model"](**inputs).pooler_output
        return self._model["classifier"](features)

    def _image_logits(self, inputs, landmarks, size):
        logits = self._logits(inputs)
        path = self.model_dir / "handshape.safetensors"
        if landmarks is None or not path.is_file():
            return logits
        from .handshape_model import STATIC_LETTERS, handshape_logits

        geometry = handshape_logits(path, landmarks, size)
        image_winner = self._label_for_index(int(logits[0].argmax()))
        if image_winner in {"j", "z"}:
            return logits
        # Preserve the two motion classes. Fuse the static heads in log space.
        indices = [ascii_lowercase.index(letter) for letter in STATIC_LETTERS]
        static_logits = logits[0, indices]
        combined = static_logits.log_softmax(0) + geometry.log_softmax(0)
        winner = int(combined.argmax())
        if winner not in {int(static_logits.argmax()), int(geometry.argmax())}:
            # Both models ranked another letter first; send this capture through the retry path.
            return self._torch.zeros_like(logits)
        logits[0, indices] = combined.log_softmax(0) + static_logits.logsumexp(0)
        return logits

    def _label_for_index(self, index):
        return ascii_lowercase[int(index)]

    @property
    def classifier_name(self):
        return "clipvision-asl-fingerspelling"


@lru_cache(maxsize=1)
def get_alphabet_clip_predictor():
    predictor = AlphabetClipPredictor(
        Path(settings.BASE_DIR).parent / "data" / "models" / "asl_clip",
        min_confidence=float(os.getenv("ASL_ALPHABET_CLIP_MIN_CONFIDENCE", "0.60")),
    )
    if not predictor.is_available:
        raise RecognitionDependencyError("Install the alphabet checkpoint with python manage.py install_alphabet_clip.")
    return predictor
