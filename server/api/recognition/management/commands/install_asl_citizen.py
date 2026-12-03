import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Install the official ASL Citizen I3D weights and derive their label order."

    def add_arguments(self, parser):
        parser.add_argument("weights_zip", type=Path)
        parser.add_argument("train_csv", type=Path)

    def handle(self, weights_zip, train_csv, **options):
        name = "ASL_citizen_I3D_weights.pt"
        with ZipFile(weights_zip) as archive:
            weights = archive.read(name)
        with train_csv.open(newline="", encoding="utf-8-sig") as stream:
            labels = sorted({row["Gloss"].strip() for row in csv.DictReader(stream)})
        glosses = ("\n".join(labels) + "\n").encode()
        if hashlib.sha256(weights).hexdigest() != "3538319620331d5ba731e0f9ac79161deeb37a895b7680d215864fc00a14477d":
            raise CommandError("Expected Microsoft's checkpoints_v1 I3D weights.")
        if hashlib.sha256(glosses).hexdigest() != "ed77a4fcb2e28e202ce6bb240a2a8d86fe282d5ced91d4678437627bb024e6bf":
            raise CommandError("Expected the original ASL Citizen training split.")
        folder = Path(settings.BASE_DIR).parent / "data/models/asl_citizen_i3d"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(weights)
        (folder / "glosses.txt").write_bytes(glosses)
        self.stdout.write(f"Installed ASL Citizen I3D in {folder}")
