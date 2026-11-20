---
name: mimical-app
description: Develop Mimical’s Expo and Django ASL lessons, exercise capture, progress, and local recognition feedback. Use for Mimical code changes, model evaluation, or debugging predictions from practice attempts.
---

# Working on Mimical

Start with the project README for environment setup. Expo Router discovers files in mobile/app. The exercise route delegates to mobile/features/exercise/ExerciseScreen.tsx. Keep reusable exercise components outside the route tree. Follow the imports in mobile/lib/auth-api.ts for the mobile-to-Django contract. The configured base URL ends in /api/auth.

For a photo prediction, trace AlphabetPredictView in server/api/recognition/views.py through hand_detection.py, alphabet_cnn.py and alphabet_feedback.py. The bundled ResNet accepts 24 static ASL letters. J and Z require motion. Keep the requested letter out of inference inputs and compare it after prediction. Preserve the retry path for missing hands or unclear predictions. Use measured landmarks for concrete finger or framing cues. Keep classifier confidence distinct from credit for matching the requested letter.

For a video attempt, start in server/api/lessons/sign_verifier.py. Template matching and classifier fallback use different evidence. Inspect compare.py and feedback_rules.py for template scores and services.py for the WLASL fallback. Verify that expected signs and lesson vocabulary resolve to the model’s class labels before interpreting a score.

Run Django tests from server/api and TypeScript checks from mobile. For recognition changes, exercise the multipart endpoint with a known sign and a mismatch. Report dataset results separately from camera recordings. For an accuracy comparison, keep the same held-out signers and clips for both versions and record false accepts, false rejects, and requests for a retake per sign. Confirm feedback wording with an ASL educator before describing it as validated coaching.
