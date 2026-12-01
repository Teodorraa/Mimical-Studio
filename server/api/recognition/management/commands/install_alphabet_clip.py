from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand
from huggingface_hub import snapshot_download


class Command(BaseCommand):
    help = "Install the pinned ASL alphabet CLIP checkpoint for local inference."

    def handle(self, *args, **options):
        directory = Path(settings.BASE_DIR).parent / "data" / "models" / "asl_clip"
        snapshot_download(
            repo_id="aalof/clipvision-asl-fingerspelling",
            revision="cdb777fa40014b49aeae330616a03e935a66a7c7",
            allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"],
            local_dir=directory,
        )
        self.stdout.write(f"Installed ASL alphabet CLIP in {directory}")
