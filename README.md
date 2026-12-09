# Mimical

Mimical teaches beginner American Sign Language through short lessons, demonstrations and recorded practice. The Expo app handles the camera and exercise flow. Django manages accounts, progress and feedback. A fresh database seeds 11 lessons and 127 exercises.

## Project map

| Directory | Contents |
| --- | --- |
| mobile/app | Expo Router entry points, account and lesson screens |
| mobile/features/exercise | Practice screen, result cards, formatting and styles |
| mobile/lib | API client and demonstration-video mapping |
| server/api/users and lessons | Token authentication, password reset, curriculum, attempts and progression |
| server/api/recognition | Hand detection, alphabet prediction, video comparison and coaching rules |
| server/data | Inference-ready alphabet checkpoint and reference clips |
| server/model_cache | Local MediaPipe and Hugging Face artifacts used by the recognition code |
| server/training | Alphabet training script. Run with --help for dataset and output options |
| docs | Original project presentation |

## Run locally

The verified Python environment used Python 3.14 on Apple Silicon. From the project root, start Django in one terminal.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r server/requirements.txt
cd server/api
python manage.py migrate
python manage.py seed
python manage.py runserver 0.0.0.0:8000
```

In another terminal, start Expo with Node 20.19.4 or newer.

```sh
cd mobile
npm ci --legacy-peer-deps
npm start
```

On a phone, use the same network as the server. Expo normally detects the development host. To override it, copy mobile/.env.example to mobile/.env, replace YOUR_LOCAL_IP with the computer’s LAN address and restart Expo. The URL ends in /api/auth. Register a fresh account. Registration and password reset codes use Gmail SMTP with mimical.studio.team@gmail.com as the default sender. Set EMAIL_HOST_PASSWORD to a valid app password for the sending account in server/api/.env. For terminal-only development, explicitly set EMAIL_BACKEND=django.core.mail.backends.console.EmailBackend.

## Run the backend in Docker

Docker Compose can run the Django development server while Expo stays on the host
machine. This keeps camera access working in Expo Go and lets the phone reach
the backend over your LAN.

```sh
docker compose up --build
```

In another terminal, seed the initial lessons and exercises once:

```sh
docker compose exec backend python manage.py seed
```

The API is available at `http://localhost:8000/api/auth` on the computer. For a
physical phone, copy `mobile/.env.example` to `mobile/.env`, set
`EXPO_PUBLIC_API_BASE_URL` to `http://<COMPUTER_LAN_IP>:8000/api/auth`, then
start Expo from `mobile` with `npm start`. Keep the phone and computer on the
same trusted network. The backend source and SQLite database are mounted from
`server/api`, so code changes reload and local data remains after stopping the
containers. Stop the service with `docker compose down`.

The image includes the recognition model assets under `server/data` and
`server/model_cache` (about 550 MB before dependencies). This Compose setup is
for local development only; the Django settings are not hardened for production.

Lesson cards follow a fixed curriculum order. Practice and quiz exercises are shuffled together when a lesson loads, and the session follows that order. Practice results show
whether the target sign was recognized rather than numeric scores or confidence
percentages.

## How practice feedback works

**Alphabet practice.** All 26 letters have a camera exercise. The app sends the
24 static letters to the photo endpoint and records video for J and Z. The
photo recognizer compares 21 hand landmarks against labeled handshapes, then
uses the configured image classifier for ambiguous matches. Its reference
examples come from the bundled demos, ASL Signbank letter recordings on
[SignASL](https://www.signasl.org/sign/j), and [ASL University's alphabet photos](https://www.lifeprint.com/asl101/fingerspelling/abc.htm).
The expected letter enters only when scoring the prediction. J and Z use
the shape of the moving fingertip's path and require several tracked frames.

**Video practice.** The recognizer ranks the recording against the local
vocabulary before checking the exercise target. Handshape, position and
motion measurements support up to two practice tips. MOTHER and FATHER
also use open-hand and thumb placement evidence across multiple frames
when the video model is uncertain or predicts one of those two signs. A recognized target earns
full exercise credit even when a tip is shown. Low tracking coverage produces
a camera-framing tip. A different
detected sign earns zero accuracy credit. Signs outside the reference
vocabulary can use the cached [WLASL classifier](https://huggingface.co/sharonn18/tgcn-wlasl).
Run `python manage.py seed` after migrating an existing local setup to add
the remaining alphabet exercises in new positions.

## Publish the web app

See the [HTTPS deployment guide](deploy/README.md) to serve the Expo web app and Django API together on a single Docker host.

## Checking a change

Run `python manage.py test` in server/api and `npx tsc --noEmit` in mobile. The project skill is available as `$mimical-app` when this folder is open in Codex.

The MIT license is in LICENSE. Track the source and usage terms of demo videos, training data and model weights separately when preparing a commercial release.

### Additional local recognition models

**Alphabet CLIP.** From `server/api` with the backend environment active, run
`python manage.py install_alphabet_clip` to fetch the pinned
[alphabet checkpoint](https://huggingface.co/aalof/clipvision-asl-fingerspelling).
Select it with `ASL_ALPHABET_CLASSIFIER=clip` in `server/api/.env` and restart
Django. Automatic selection also uses CLIP after landmark reference matching.
Older `cnn` settings use this same path unless `ASL_ALPHABET_CNN_MODEL_DIR`
specifies a custom checkpoint. Use `rules` for limited landmark-only inference. CLIP runs on the detected hand crop, ranks all 26 labels, and asks
for another capture if J or Z wins or the best confidence falls below
`ASL_ALPHABET_CLIP_MIN_CONFIDENCE` (default 0.60). This threshold is provisional.

**ASL Citizen I3D.** For research comparisons, install the official
[I3D weights ZIP](https://github.com/microsoft/ASL-citizen-code/releases/tag/checkpoints_v1)
and use the training CSV from the [ASL Citizen dataset](https://www.microsoft.com/en-us/research/project/asl-citizen/).
Run `python manage.py install_asl_citizen /path/to/ASL_citizen_I3D_weights.zip /path/to/splits/train.csv`
from `server/api`. Set `ASL_CITIZEN_SECOND_OPINION=1` in `server/api/.env` and restart Django.
Video verification then returns the top three unrestricted dataset labels and their
confidence percentages in `asl_citizen_candidates`. Existing templates provide
the exercise grade and coaching. An unavailable second opinion returns an empty
list and logs the cause. The API retains the dataset's exact labels, including
numbered variants. Inference uses only local assets. The backbone comes from
[Microsoft's implementation](https://github.com/microsoft/ASL-citizen-code/blob/17f0148b00ef87a5957ec103da8d10bd8eb1fa23/I3D/pytorch_i3d.py)
with its license in `server/api/recognition/asl_citizen/LICENSE`. Review the
[dataset terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/)
before deployment. Checkpoint files are installed separately from Git.


**Additional local examples.** The configured backend combines the alphabet
CLIP model with a handshape classifier trained on 21 hand landmarks. To
rebuild the handshape classifier, run `python manage.py train_handshape /path/to/landmarks.csv`
from `server/api` using the [training data format](https://github.com/harshittt15/sign-language-translator/tree/2dbc644694b0283af1f5938a84596b8797af2d6a/data/processed).

The local video recognizer combines ASL Citizen I3D appearance features with
a classifier trained on handshape, hand movement relative to the face and
shoulders, and separation between hands. Its local bank contains 320 examples
across 48 words and numbers, including 272 training clips from
[WLASL](https://github.com/dxli94/WLASL). Hand tracking succeeded on 269 of
those training clips. For video frames where Holistic tracks a hand but misses the face, the backend
can recover face landmarks with Google's standalone MediaPipe Face Landmarker.
Install the [version 1 model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
as `face_landmarker.task` alongside `holistic_landmarker.task` in
`server/model_cache/mediapipe`. Install the [Hand Landmarker version 1 model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)
as `hand_landmarker.task` in the same folder. The local word
classifier also learns fingertip trajectories relative to the face from tracked
examples. It uses that evidence to confirm an otherwise ambiguous prediction.

A second classifier trained on finger bends, fingertip distances and wrist travel
can confirm an ambiguous first choice. A weak gallery guess is discarded when the combined
model cannot distinguish the leading signs. To rebuild the
bank, install I3D as described above, then run
`python manage.py build_word_examples ../../training/word_examples.csv`
from `server/api`. The checked-in manifest records the 320 example sources
and downloads the pinned WLASL clips during the build. A custom manifest
can use the columns `sign,video` with local paths relative to the manifest
or HTTPS URLs. Set
`ASL_USE_WORD_EXAMPLES=1` in `server/api/.env` and restart Django. These
trained files are local to this checkout. Review the source datasets’ usage
terms before distributing models or deploying the feature.

**Checks on recognition.** The 24 static reference letters matched. The app
identified all 53 original clips and both motion letters when replayed against
their own references. On 22 separate ASL Search photos used during development,
17 letters matched, A, N and P were misidentified, and K and T needed a retake.
Both ASL Search motion-letter examples matched.

Across 44 WLASL validation clips and 32 development clips, the previous
version made 50 correct identifications, 12 wrong predictions, and 14 retakes.
The updated family-sign and face-landmark checks made 53 correct
identifications, 12 wrong predictions, and 11 retakes. The two sets
include clips visually similar to training or reference examples. These checks
use dictionary videos.
Accuracy on learner phone recordings still needs evaluation.
