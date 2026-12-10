# Mimical

**Learn your first American Sign Language (ASL) signs with your phone camera.**

Watch a demonstration, try the sign yourself, and get feedback on what the app saw. Mimical starts with fingerspelling and moves into everyday signs such as greetings, numbers, colors, and questions.

A fresh database includes **11 lessons** and **127 exercises**, with camera practice for **all 26 letters**.

[Run locally](#run-locally) · [Practice feedback](#practice-feedback) · [Recognition models](#recognition-models) · [Project map](#project-map)

## What a lesson looks like

1. **Watch.** Open **Greetings** and watch the demo for **HELLO**.
2. **Practice.** Record yourself signing it. Mimical tells you if it recognized the sign and can offer a tip on handshape, position, or movement.
3. **Check your recall.** In a quiz, watch a sign and type what it means. The app saves your progress and practice streak as you complete exercises.

Lessons appear in a fixed order. Each session shuffles camera practice and quizzes together.

## Run locally

Start one Django backend and then launch Expo in a second terminal. The native backend was verified with **Python 3.14 on Apple Silicon**. For Expo, use **Node.js 20.19.4 or newer**.

### 1. Start Django

From the repository root, choose either setup.

**With Python**

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r server/requirements.txt
cd server/api
python manage.py migrate
python manage.py seed
python manage.py runserver 0.0.0.0:8000
```

On an existing local setup, rerun `python manage.py seed` after migrating to add the remaining alphabet exercises.

**With Docker Compose**

```sh
docker compose up --build
```

After Django starts, seed the curriculum from a second terminal at the repository root.

```sh
docker compose exec backend python manage.py seed
```

Compose runs migrations on startup and mounts `server/api` so edits reload and SQLite data survives `docker compose down`. The development image includes reference clips and the model assets present in `server/data` and `server/model_cache` at build time. Expo runs on the host in both setups.

### 2. Launch Expo

Open a separate terminal at the repository root and start Expo.

```sh
cd mobile
npm ci --legacy-peer-deps
npm start
```

Open the app in Expo Go with your phone and computer on the same network. Expo usually detects the host automatically. If the phone cannot reach Django, copy [`mobile/.env.example`](mobile/.env.example) to `mobile/.env`, set the value below using your computer's LAN IP, and restart Expo.

```dotenv
EXPO_PUBLIC_API_BASE_URL=http://<COMPUTER_LAN_IP>:8000/api/auth
```

The API base URL on the computer is `http://localhost:8000/api/auth`.

### 3. Read your verification code

For local testing, add this line to `server/api/.env` and restart the backend before registering. Registration and password reset codes will appear in the Django terminal or, with Docker, in `docker compose logs backend`.

```dotenv
EMAIL_BACKEND=django.core.mail.backends.console.EmailBackend
```

To deliver codes by email, use the default Gmail SMTP backend and set `EMAIL_HOST_PASSWORD` to an app password for the sending account. The default account is `mimical.studio.team@gmail.com`. Set `EMAIL_HOST_USER` if you use a different account.

## Practice feedback

| What you practice | How Mimical checks it |
| --- | --- |
| **24 static letters** | A photo captures 21 hand landmarks. The recognizer compares them with labeled handshapes and uses the configured image classifier for ambiguous matches. It predicts the letter before scoring it against the exercise target. |
| **J and Z** | A short video captures the fingertip's path across several tracked frames. |
| **Words and numbers** | The recognizer ranks the recording against local sign templates before checking the exercise target. It can offer up to two tips about handshape, position, and motion. Low tracking coverage prompts a framing tip. |

The practice screen shows whether the sign was recognized and can suggest a retake. A recognized target earns full exercise credit even when the app offers a tip. A different sign earns zero accuracy credit. The cached [WLASL classifier](https://huggingface.co/sharonn18/tgcn-wlasl) can handle signs outside the reference vocabulary.

Alphabet reference examples come from bundled demos, [ASL Signbank recordings on SignASL](https://www.signasl.org/sign/j), and [ASL University's alphabet photos](https://www.lifeprint.com/asl101/fingerspelling/abc.htm).

### Recognition checks

| Development check | Result |
| --- | --- |
| Bundled references replayed against themselves | All 24 static letter references, all 53 original clips, and both motion letters matched. |
| Separate ASL Search examples | 17 of 22 static photos matched. A, N, and P were misidentified. K and T needed a retake. Both motion-letter examples matched. |
| 44 WLASL validation clips and 32 development clips | Correct identifications rose from 50 to 53 after the family-sign and face-landmark updates. Wrong predictions stayed at 12 and retakes fell from 14 to 11. |

The clip sets use dictionary videos and include examples visually similar to training or reference material. Accuracy on learner phone recordings still needs evaluation.

## Project map

| Path | What you'll find |
| --- | --- |
| [`mobile/app`](mobile/app) | Expo Router screens for accounts, lessons, and the alphabet |
| [`mobile/features/exercise`](mobile/features/exercise) and [`mobile/lib`](mobile/lib) | Camera practice, result cards, the API client, and demo video mapping |
| [`server/api/users`](server/api/users) and [`server/api/lessons`](server/api/lessons) | Authentication, curriculum, attempts, and progress |
| [`server/api/recognition`](server/api/recognition) | Hand tracking, alphabet prediction, video comparison, and coaching |
| [`server/data`](server/data) and [`server/model_cache`](server/model_cache) | Model checkpoints, reference clips, and cached MediaPipe and Hugging Face assets |
| [`server/training`](server/training) | Alphabet training script and the video example manifest. The training script accepts `--help`. |

### Test and deploy

- **Backend** — Run `python manage.py test` from `server/api` with the backend environment active.
- **Frontend** — Run `npx tsc --noEmit` from `mobile`.
- **Web deployment** — The production setup serves Expo web and Django together over HTTPS. [Deployment guide](deploy/README.md)

## Recognition models

Run the commands below from `server/api` with the backend environment active. Add the environment settings to `server/api/.env` and restart Django after changing them.

<details>
<summary>Alphabet CLIP and handshape classifier</summary>

Install the pinned CLIP checkpoint so the photo endpoint can classify letters when landmark matching is inconclusive.

```sh
python manage.py install_alphabet_clip
```

With Docker, run `docker compose exec backend python manage.py install_alphabet_clip` after the service starts. This installs the checkpoint in the current container. To include it in the image, install it on the host before building.

Set `ASL_ALPHABET_CLASSIFIER=clip` to select CLIP explicitly. The default `auto` mode also uses CLIP after landmark matching. The legacy `cnn` setting uses the same path unless `ASL_ALPHABET_CNN_MODEL_DIR` points to a custom checkpoint. Use `rules` for landmark-only inference.

CLIP ranks all 26 labels using the detected hand crop. The photo endpoint asks for a retake if J or Z ranks first or confidence falls below `ASL_ALPHABET_CLIP_MIN_CONFIDENCE`, which defaults to a provisional 0.60. [Alphabet checkpoint](https://huggingface.co/aalof/clipvision-asl-fingerspelling)

When available, a trained handshape classifier adds evidence from 21 landmarks. Rebuild it with the command below. [Training data format](https://github.com/harshittt15/sign-language-translator/tree/2dbc644694b0283af1f5938a84596b8797af2d6a/data/processed)

```sh
python manage.py train_handshape /path/to/landmarks.csv
```

</details>

<details>
<summary>ASL Citizen I3D second opinion</summary>

Install the official I3D weights ZIP and use the original ASL Citizen training split CSV. [I3D weights](https://github.com/microsoft/ASL-citizen-code/releases/tag/checkpoints_v1) · [ASL Citizen dataset](https://www.microsoft.com/en-us/research/project/asl-citizen/)

```sh
python manage.py install_asl_citizen /path/to/ASL_citizen_I3D_weights.zip /path/to/splits/train.csv
```

Set `ASL_CITIZEN_SECOND_OPINION=1` to return the top three dataset labels and confidence percentages in `asl_citizen_candidates`. The API preserves exact labels, including numbered variants. The exercise grade and coaching still come from the regular recognition pipeline. If the model is unavailable, the API returns an empty list and logs the cause.

Inference uses local assets, and the checkpoint is installed separately from Git. [Microsoft's implementation](https://github.com/microsoft/ASL-citizen-code/blob/17f0148b00ef87a5957ec103da8d10bd8eb1fa23/I3D/pytorch_i3d.py) · [Backbone license](server/api/recognition/asl_citizen/LICENSE) · [Dataset terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/)

</details>

<details>
<summary>Local video examples and MediaPipe models</summary>

The optional word recognizer combines I3D appearance features with handshape and motion measurements, including fingertip paths relative to the face and the distance between hands. A second classifier uses finger bends, fingertip distances, and wrist travel to confirm ambiguous matches. When the video model is uncertain about MOTHER and FATHER, open handshape and thumb placement across frames can help distinguish them.

The [checked-in manifest](server/training/word_examples.csv) lists 326 examples across 48 words and numbers, including 278 WLASL training clips. Hand tracking succeeded on 275 of those clips. Build the bank after installing I3D, then set `ASL_USE_WORD_EXAMPLES=1`. The command downloads the pinned clips and stores the trained bank locally. A custom manifest can use `sign,video` columns with paths relative to the manifest or HTTPS URLs. [WLASL](https://github.com/dxli94/WLASL)

```sh
python manage.py build_word_examples ../training/word_examples.csv
```

If Holistic tracks a hand but misses the face, the standalone Face Landmarker can recover face landmarks. Save the version 1 downloads as `face_landmarker.task` and `hand_landmarker.task` alongside `holistic_landmarker.task` in `server/model_cache/mediapipe`. [Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) · [Hand Landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)

</details>

## License and credits

The project uses the MIT License. Check the source terms for demo videos, datasets, and model weights before redistributing assets or deploying the recognition models. [MIT License](LICENSE) · [Reference video notes](server/data/reference_videos/README.md)
