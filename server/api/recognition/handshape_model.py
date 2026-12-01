"""Static letter classification from normalized MediaPipe joints."""

from functools import lru_cache
from string import ascii_lowercase

import torch
from torch import nn
from safetensors.torch import load_file

from .alphabet_references import hand_descriptor


STATIC_LETTERS = ascii_lowercase.replace("j", "").replace("z", "")


def build_classifier():
    return nn.Sequential(
        nn.Flatten(), nn.Linear(63, 192), nn.ReLU(), nn.Dropout(0.15),
        nn.Linear(192, 128), nn.ReLU(), nn.Linear(128, len(STATIC_LETTERS)),
    )


@lru_cache(maxsize=1)
def _load_model(path):
    model = build_classifier()
    model.load_state_dict(load_file(str(path)))
    return model.eval()


@torch.inference_mode()
def handshape_logits(path, landmarks, size):
    hand = torch.from_numpy(hand_descriptor(landmarks, size))
    mirror = hand.clone()
    mirror[:, 0] *= -1
    return _load_model(path)(torch.stack((hand, mirror))).mean(0)
