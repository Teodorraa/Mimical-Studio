from __future__ import annotations

from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from recognition.compare import (
    SYNTHETIC_TEMPLATE_SIGNS,
    build_template_from_signasl_demo,
    ensure_template_file,
    get_reference_video_dir,
    get_reference_video_path,
    list_reference_video_signs,
    save_template_from_video,
)
from recognition.mediapipe_utils import normalize_sign_name
from recognition.signasl_sources import SIGNASL_VIDREFS, get_signasl_vidref


class Command(BaseCommand):
    help = "Precompute MediaPipe landmark templates for exercise reference signs."

    def add_arguments(self, parser):
        parser.add_argument("--sign", action="append", dest="signs", help="Sign name to build.")
        parser.add_argument(
            "--video",
            action="append",
            nargs=2,
            metavar=("SIGN", "VIDEO_PATH"),
            help="Build a template from a local reference video.",
        )
        parser.add_argument(
            "--synthetic-defaults",
            action="store_true",
            help="Allow synthetic fallback templates for supported signs that do not have reference videos.",
        )
        parser.add_argument(
            "--overwrite",
            action="store_true",
            help="Replace existing template JSON files.",
        )
        parser.add_argument(
            "--reference-dir",
            help="Directory containing per-sign reference videos named like hello.mp4 or thank_you.mov.",
        )
        parser.add_argument(
            "--prefer-local-reference-videos",
            action="store_true",
            help="Use local reference videos first instead of the exact SignASL demo clip used in quiz exercises.",
        )

    def handle(self, *args, **options):
        overwrite = options["overwrite"]
        allow_synthetic_fallback = options["synthetic_defaults"]
        built_anything = False
        reference_dir = Path(options["reference_dir"]) if options.get("reference_dir") else get_reference_video_dir()
        prefer_local_reference_videos = options["prefer_local_reference_videos"]

        for sign_name, video_path in options.get("video") or []:
            normalized_sign = normalize_sign_name(sign_name)
            path = Path(video_path)
            if not path.exists():
                raise CommandError(f"Video not found: {path}")
            saved_path = save_template_from_video(normalized_sign, path, overwrite=overwrite)
            self.stdout.write(self.style.SUCCESS(f"Built template for {normalized_sign}: {saved_path}"))
            built_anything = True

        requested_signs = [normalize_sign_name(sign_name) for sign_name in (options.get("signs") or [])]
        if not requested_signs:
            if allow_synthetic_fallback:
                requested_signs = list(dict.fromkeys(list(SIGNASL_VIDREFS.keys()) + list(SYNTHETIC_TEMPLATE_SIGNS)))
            else:
                requested_signs = list(dict.fromkeys(list(SIGNASL_VIDREFS.keys()) + list_reference_video_signs(reference_dir=reference_dir)))

        for sign_name in requested_signs:
            if get_signasl_vidref(sign_name) is not None and not prefer_local_reference_videos:
                try:
                    saved_path = build_template_from_signasl_demo(
                        sign_name,
                        overwrite=overwrite,
                        reference_dir=reference_dir,
                    )
                    self.stdout.write(
                        self.style.SUCCESS(
                            f"Built template for {sign_name} from the exact SignASL quiz demo: {saved_path}"
                        )
                    )
                    built_anything = True
                    continue
                except Exception as exc:
                    if not allow_synthetic_fallback and get_reference_video_path(sign_name, reference_dir=reference_dir) is None:
                        raise CommandError(
                            f"Could not fetch the SignASL quiz demo for '{sign_name}': {exc}"
                        ) from exc

            reference_video_path = get_reference_video_path(sign_name, reference_dir=reference_dir)
            if reference_video_path is not None:
                saved_path = save_template_from_video(sign_name, reference_video_path, overwrite=overwrite)
                self.stdout.write(
                    self.style.SUCCESS(f"Built template for {sign_name} from reference video: {saved_path}")
                )
                built_anything = True
                continue

            if allow_synthetic_fallback:
                saved_path = ensure_template_file(
                    sign_name,
                    overwrite=overwrite,
                    allow_synthetic_fallback=True,
                    reference_dir=reference_dir,
                )
                self.stdout.write(
                    self.style.WARNING(
                        f"No reference video found for {sign_name} in {reference_dir}. "
                        f"Used synthetic fallback: {saved_path}"
                    )
                )
                built_anything = True
                continue

            raise CommandError(
                f"No SignASL demo or reference video could be resolved for '{sign_name}'. "
                "Add a matching clip, check network access, or rerun with --synthetic-defaults to allow fallback templates."
            )

        if not built_anything:
            raise CommandError(
                f"No templates were generated. Add reference videos to {reference_dir}, "
                "pass --video SIGN VIDEO_PATH, or rerun with --synthetic-defaults."
            )
