import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from safetensors.torch import save_file

from recognition.alphabet_references import _references
from recognition.handshape_model import STATIC_LETTERS, build_classifier


def rotation_batch(angles, axis):
    c, s = angles.cos(), angles.sin()
    zero, one = torch.zeros_like(s), torch.ones_like(s)
    entries = {
        "x": (one, zero, zero, zero, c, -s, zero, s, c),
        "y": (c, zero, s, zero, one, zero, -s, zero, c),
        "z": (c, -s, zero, s, c, zero, zero, zero, one),
    }
    return torch.stack(entries[axis], dim=1).reshape(-1, 3, 3)


class Command(BaseCommand):
    help = "Train a static letter head from a labeled CSV of 21 wrist-relative XYZ landmarks."

    def add_arguments(self, parser):
        parser.add_argument("csv_file", type=Path)

    def handle(self, csv_file, **options):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        hands, targets = [], []
        columns = [f"feature_{i}" for i in range(63)]
        with csv_file.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"label", *columns}.issubset(reader.fieldnames or []):
                raise CommandError("Expected label and feature_0 through feature_62.")
            for row in reader:
                label = row["label"].strip().lower()
                if len(label) != 1 or label not in STATIC_LETTERS:
                    continue
                hand = np.array([row[column] for column in columns], np.float32).reshape(21, 3)
                hand -= hand[0].copy()
                scale = np.linalg.norm(hand[9])
                if np.isfinite(hand).all() and scale > 1e-6:
                    hands.append(hand / scale)
                    targets.append(STATIC_LETTERS.index(label))
        if len(set(targets)) != len(STATIC_LETTERS):
            raise CommandError("Training data must contain all 24 static letters.")
        labels, anchors = _references()
        for label, hand in zip(labels, anchors):
            hands.extend([hand] * 8)
            targets.extend([STATIC_LETTERS.index(label)] * 8)
        x, y = torch.from_numpy(np.stack(hands)), torch.tensor(targets)
        net = build_classifier()
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
        for _ in range(75):
            for index in torch.randperm(len(x)).split(192):
                batch = x[index].clone()
                n = len(index)
                batch[:, :, 0] *= torch.where(torch.rand(n) > 0.5, 1, -1)[:, None]
                for axis, sigma in (("x", 0.13), ("y", 0.20), ("z", 0.16)):
                    batch = batch @ rotation_batch(torch.randn(n) * sigma, axis)
                batch += torch.randn_like(batch) * 0.018
                loss = torch.nn.functional.cross_entropy(net(batch), y[index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        folder = Path(settings.BASE_DIR).parent / "data/models/asl_clip"
        folder.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            save_file(net.eval().state_dict(), str(temp_path))
            temp_path.replace(folder / "handshape.safetensors")
        finally:
            temp_path.unlink(missing_ok=True)
        self.stdout.write("Installed the trained handshape classifier.")
