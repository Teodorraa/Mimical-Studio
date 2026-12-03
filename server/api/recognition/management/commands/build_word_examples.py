import csv
import json
import tempfile
from urllib.parse import urlparse
from urllib.request import urlretrieve
from pathlib import Path

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from recognition.asl_citizen.inference import example_form, word_embedding
from recognition.mediapipe_utils import normalize_sign_name


class Command(BaseCommand):
    help = "Build a local I3D example bank from a CSV with sign and video columns."

    def add_arguments(self, parser):
        parser.add_argument("manifest", type=Path)

    def handle(self, manifest, **options):
        features, labels, forms = [], [], {}
        with tempfile.TemporaryDirectory() as download_dir, manifest.open(
            newline="", encoding="utf-8-sig"
        ) as stream:
            reader = csv.DictReader(stream)
            if not {"sign", "video"}.issubset(reader.fieldnames or []):
                raise CommandError("The CSV needs sign and video columns.")
            for row in reader:
                sign = normalize_sign_name(row["sign"])
                if len(sign) < 2:
                    raise CommandError("Use word labels in the video example bank.")
                source = row["video"]
                parsed = urlparse(source)
                video = manifest.parent / source
                if parsed.scheme == "https":
                    video = Path(download_dir) / f"{len(labels)}.mp4"
                    urlretrieve(source, video)
                features.append(word_embedding(video))
                form = example_form(video) if row.get("form") != "0" else None
                if form:
                    forms[f"form_{len(labels)}"] = np.frombuffer(json.dumps(form).encode(), dtype=np.uint8)
                labels.append(sign)
        if len(set(labels)) < 2:
            raise CommandError("At least two distinct signs are needed for ranking.")
        folder = Path(settings.BASE_DIR).parent / "data/models/asl_citizen_i3d"
        folder.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            np.savez_compressed(temp_path, labels=labels, features=np.stack(features), **forms)
            temp_path.replace(folder / "word_examples.npz")
        finally:
            temp_path.unlink(missing_ok=True)
        self.stdout.write(f"Installed {len(labels)} video examples covering {len(set(labels))} words.")
