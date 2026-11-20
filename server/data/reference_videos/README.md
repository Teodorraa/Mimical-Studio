Place real reference clips for sign-template generation in this folder.

Naming:
- Use the normalized sign name as the filename stem.
- Supported extensions: `.mp4`, `.mov`, `.webm`, `.m4v`
- Examples: `hello.mp4`, `thank_you.mov`, `water.webm`

Template generation:
- Run `python manage.py build_sign_templates --overwrite` to rebuild templates from every reference clip found here.
- Run `python manage.py build_sign_templates --sign hello --sign water --overwrite` to rebuild specific signs from their matching clips.
- Add `--synthetic-defaults` only when you explicitly want synthetic fallback templates for signs that do not have reference videos yet.

SignASL quiz demos:
- For mapped lesson signs, the backend now prefers the exact SignASL quiz demo video first and caches it under `reference_videos/signasl/`.
- Run `python manage.py build_sign_templates --overwrite` to rebuild those templates from the same exact demo clips shown in the quiz exercises.
- Add `--prefer-local-reference-videos` if you want to override the quiz demo source with local files in this folder.
