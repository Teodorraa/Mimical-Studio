from io import BytesIO
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework import status
from rest_framework.test import APITestCase
import numpy as np
from PIL import Image

from .compare import (
    build_synthetic_template,
    build_template_from_signasl_demo,
    compare_sequence_to_template,
    ensure_template_file,
    _extract_video_source_from_widget_html,
    _normalize_remote_url,
    get_sign_scoring_config,
    get_score_weights,
    has_template_support,
)
from .signasl_sources import get_signasl_widget_url
from .exceptions import RecognitionDependencyError
from .feedback_rules import build_exercise_feedback
from .foreground_utils import apply_foreground_mask, extract_segmentation_mask
from .alphabet_feedback import analyze_asl_landmarks, classify_asl_landmarks


def make_landmark(x: float, y: float, z: float = 0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def build_two_finger_landmarks(index_tip_x: float, middle_tip_x: float):
    points = [(0.5, 1.0, 0.0)] * 21

    # Wrist
    points[0] = (0.50, 1.00, 0.0)

    # Thumb tucked in so this is not classified as K
    points[1] = (0.53, 0.88, 0.0)
    points[2] = (0.55, 0.84, 0.0)
    points[3] = (0.57, 0.80, 0.0)
    points[4] = (0.58, 0.78, 0.0)

    # Index finger up
    points[5] = (0.44, 0.72, 0.0)
    points[6] = (0.43, 0.60, 0.0)
    points[7] = (0.42, 0.42, 0.0)
    points[8] = (index_tip_x, 0.18, 0.0)

    # Middle finger up
    points[9] = (0.56, 0.72, 0.0)
    points[10] = (0.55, 0.60, 0.0)
    points[11] = (0.54, 0.40, 0.0)
    points[12] = (middle_tip_x, 0.18, 0.0)

    # Ring finger folded
    points[13] = (0.61, 0.76, 0.0)
    points[14] = (0.61, 0.86, 0.0)
    points[15] = (0.61, 0.90, 0.0)
    points[16] = (0.61, 0.92, 0.0)

    # Pinky folded
    points[17] = (0.68, 0.77, 0.0)
    points[18] = (0.68, 0.87, 0.0)
    points[19] = (0.68, 0.91, 0.0)
    points[20] = (0.68, 0.93, 0.0)

    return [make_landmark(*point) for point in points]


def build_k_landmarks():
    landmarks = build_two_finger_landmarks(0.36, 0.62)
    landmarks[4] = make_landmark(0.55, 0.63, 0.0)
    return landmarks


def build_four_finger_landmarks(*, pinky_up: bool, spread: float):
    points = [(0.5, 1.0, 0.0)] * 21

    points[0] = (0.50, 1.00, 0.0)

    # Thumb tucked across the palm.
    points[1] = (0.53, 0.88, 0.0)
    points[2] = (0.52, 0.82, 0.0)
    points[3] = (0.50, 0.78, 0.0)
    points[4] = (0.49, 0.76, 0.0)

    points[5] = (0.36, 0.74, 0.0)
    points[6] = (0.34, 0.60, 0.0)
    points[7] = (0.33, 0.40, 0.0)
    points[8] = (0.33 - spread, 0.16, 0.0)

    points[9] = (0.49, 0.72, 0.0)
    points[10] = (0.49, 0.58, 0.0)
    points[11] = (0.49, 0.38, 0.0)
    points[12] = (0.49, 0.15, 0.0)

    points[13] = (0.62, 0.74, 0.0)
    points[14] = (0.63, 0.60, 0.0)
    points[15] = (0.64, 0.40, 0.0)
    points[16] = (0.65 + spread, 0.16, 0.0)

    points[17] = (0.74, 0.77, 0.0)
    if pinky_up:
        points[18] = (0.76, 0.62, 0.0)
        points[19] = (0.78, 0.42, 0.0)
        points[20] = (0.80 + spread, 0.20, 0.0)
    else:
        points[18] = (0.75, 0.88, 0.0)
        points[19] = (0.75, 0.91, 0.0)
        points[20] = (0.75, 0.94, 0.0)

    return [make_landmark(*point) for point in points]


def build_test_image():
    image = Image.new("RGB", (12, 12), color="white")
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return SimpleUploadedFile("hand.jpg", buffer.getvalue(), content_type="image/jpeg")


class RecognitionHealthTests(APITestCase):
    @patch("recognition.views.get_recognition_service")
    def test_health_endpoint_returns_status(self, mock_service_factory):
        mock_service = mock_service_factory.return_value
        mock_service.health.return_value = {
            "status": "ready",
            "model_ready": True,
            "dependencies_ready": True,
            "supported_lessons": [1, 2, 5],
            "configured_model": "sharonn18/tgcn-wlasl",
            "configured_variant": "asl2000",
            "cache_dir": "C:/tmp",
            "warnings": [],
        }

        response = self.client.get("/api/recognition/health/")

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["status"], "ready")


class AlphabetClassifierTests(APITestCase):
    def test_classify_k_when_thumb_supports_middle_finger(self):
        letter, confidence = classify_asl_landmarks(build_k_landmarks())

        self.assertEqual(letter, "k")
        self.assertGreaterEqual(confidence, 50.0)

    def test_classify_v_when_index_and_middle_are_spread(self):
        landmarks = build_two_finger_landmarks(0.34, 0.66)

        letter, confidence = classify_asl_landmarks(landmarks)

        self.assertEqual(letter, "v")
        self.assertGreater(confidence, 0)

    def test_classify_r_when_index_and_middle_are_close(self):
        landmarks = build_two_finger_landmarks(0.56, 0.46)

        letter, confidence = classify_asl_landmarks(landmarks)

        self.assertEqual(letter, "r")
        self.assertGreater(confidence, 0)

    def test_return_none_for_ambiguous_two_finger_shape(self):
        landmarks = build_two_finger_landmarks(0.44, 0.56)

        letter, confidence = classify_asl_landmarks(landmarks)

        self.assertIsNone(letter)
        self.assertEqual(confidence, 0.0)

    def test_analysis_distinguishes_b_from_w_using_pinky_and_spread(self):
        b_prediction = analyze_asl_landmarks(build_four_finger_landmarks(pinky_up=True, spread=0.00))
        w_prediction = analyze_asl_landmarks(build_four_finger_landmarks(pinky_up=False, spread=0.10))

        self.assertEqual(b_prediction["predicted_letter"], "b")
        self.assertEqual(w_prediction["predicted_letter"], "w")


class AlphabetPredictViewTests(APITestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username="tester",
            email="tester@example.com",
            password="password123",
        )
        self.client.force_authenticate(self.user)

    @patch.dict(os.environ, {"ASL_ALPHABET_CLASSIFIER": "rules"})
    @patch("recognition.views.detect_hand_landmarks")
    def test_returns_targeted_feedback_when_prediction_differs_from_expected(self, mock_detect_hand_landmarks):
        mock_detect_hand_landmarks.return_value = build_four_finger_landmarks(pinky_up=True, spread=0.00)

        response = self.client.post(
            "/api/recognition/alphabet/predict/",
            {"image": build_test_image(), "expected_letter": "w"},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["predicted_letter"], "b")
        self.assertEqual(response.data["expected_letter"], "w")
        self.assertFalse(response.data["is_correct"])
        self.assertEqual(response.data["handshape_score"], 0.0)
        self.assertEqual(response.data["accuracy_score"], 0.0)
        self.assertTrue(any("pinky" in item.lower() for item in response.data["feedback_items"]))

    @patch("recognition.views.reference_prediction", return_value=None)
    @patch("recognition.views.get_alphabet_clip_predictor")
    @patch("recognition.views.get_alphabet_cnn_predictor")
    def test_default_and_legacy_settings_avoid_collapsed_cnn(self, cnn, clip, reference):
        from .views import AlphabetPredictView
        landmarks = build_four_finger_landmarks(pinky_up=True, spread=0.00)
        clip.return_value.predict.return_value = SimpleNamespace(
            predicted_letter="b", confidence=90, top_predictions=[], analysis={"summary": "clip"}
        )
        for setting in (None, "auto", "cnn"):
            with self.subTest(setting=setting), patch.dict(os.environ):
                os.environ.pop("ASL_ALPHABET_CNN_MODEL_DIR", None)
                if setting is None:
                    os.environ.pop("ASL_ALPHABET_CLASSIFIER", None)
                else:
                    os.environ["ASL_ALPHABET_CLASSIFIER"] = setting
                result = AlphabetPredictView()._predict_alphabet(Image.new("RGB", (100, 100)), landmarks)
                self.assertEqual(result["predicted_letter"], "b")
        cnn.assert_not_called()

    @patch("recognition.views.detect_hand_landmarks")
    def test_motion_letters_require_video(self, detect):
        detect.return_value = build_four_finger_landmarks(pinky_up=True, spread=0.00)
        for letter in ("j", "z"):
            response = self.client.post(
                "/api/recognition/alphabet/predict/",
                {"image": build_test_image(), "expected_letter": letter},
                format="multipart",
            )
            self.assertEqual(response.status_code, 422)
            self.assertIn("movement", response.data["detail"])

    @patch.dict(os.environ, {"ASL_ALPHABET_CLASSIFIER": "cnn", "ASL_ALPHABET_CNN_MODEL_DIR": "/custom/model"})
    @patch("recognition.views.detect_hand_landmarks")
    @patch("recognition.views.get_alphabet_cnn_predictor")
    def test_uses_cnn_predictor_when_available(self, mock_predictor_factory, mock_detect_hand_landmarks):
        class FakePredictor:
            is_available = True

            def predict(self, image, landmarks=None):
                return SimpleNamespace(
                    predicted_letter="w",
                    confidence=91.4,
                    top_predictions=[
                        {"letter": "w", "confidence": 91.4},
                        {"letter": "b", "confidence": 5.2},
                        {"letter": "v", "confidence": 1.1},
                    ],
                    analysis={"summary": "cnn", "classifier": "resnet"},
                )

        mock_detect_hand_landmarks.return_value = build_four_finger_landmarks(pinky_up=False, spread=0.10)
        mock_predictor_factory.return_value = FakePredictor()

        response = self.client.post(
            "/api/recognition/alphabet/predict/",
            {"image": build_test_image(), "expected_letter": "w"},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["predicted_letter"], "w")
        self.assertEqual(response.data["analysis"]["summary"], "cnn")
        self.assertTrue(response.data["is_correct"])
        self.assertNotIn("%", response.data["coach_summary"])

        mock_detect_hand_landmarks.return_value = build_four_finger_landmarks(pinky_up=True, spread=0.00)
        response = self.client.post(
            "/api/recognition/alphabet/predict/",
            {"image": build_test_image(), "expected_letter": "w"},
            format="multipart",
        )
        self.assertTrue(any("pinky" in item.lower() for item in response.data["feedback_items"]))

    @patch("recognition.views.detect_hand_landmarks")
    def test_returns_service_unavailable_when_image_dependencies_are_missing(self, mock_detect_hand_landmarks):
        mock_detect_hand_landmarks.side_effect = RecognitionDependencyError(
            "MediaPipe dependencies are missing. Install mediapipe in your backend environment."
        )

        response = self.client.post(
            "/api/recognition/alphabet/predict/",
            {"image": build_test_image(), "expected_letter": "b"},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        self.assertIn("MediaPipe dependencies are missing", response.data["detail"])

    @patch.dict(os.environ, {"ASL_ALPHABET_CLASSIFIER": "rules"})
    @patch("recognition.views.detect_hand_landmarks")
    def test_returns_unprocessable_entity_for_malformed_landmarks(self, mock_detect_hand_landmarks):
        mock_detect_hand_landmarks.return_value = [make_landmark(0.5, 0.5, 0.0) for _ in range(5)]

        response = self.client.post(
            "/api/recognition/alphabet/predict/",
            {"image": build_test_image(), "expected_letter": "b"},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_422_UNPROCESSABLE_ENTITY)
        self.assertIn("Could not identify the hand sign clearly enough", response.data["detail"])


class TemplateComparisonTests(APITestCase):
    def test_extract_segmentation_mask_accepts_numpy_view_masks(self):
        class FakeMask:
            def numpy_view(self):
                return np.array([[[0.0], [0.8]], [[0.4], [1.0]]], dtype=np.float32)

        class FakeResult:
            segmentation_mask = FakeMask()

        mask = extract_segmentation_mask(FakeResult())

        self.assertEqual(mask.shape, (2, 2))
        self.assertAlmostEqual(float(mask[0, 1]), 0.8, places=4)

    def test_apply_foreground_mask_blurs_background_instead_of_zeroing_it(self):
        frame = np.array(
            [
                [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                [[255, 255, 0], [255, 255, 255], [0, 255, 255]],
                [[128, 0, 255], [255, 128, 0], [32, 32, 32]],
            ],
            dtype=np.uint8,
        )
        mask = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.8, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

        isolated = apply_foreground_mask(frame, mask, threshold=0.12)

        self.assertIsNotNone(isolated)
        self.assertGreater(int(isolated[0, 0, 0]), 200)
        self.assertGreater(int(isolated[0, 1, 0]), 0)
        self.assertGreater(int(isolated[0, 1, 1]), 0)
        self.assertNotEqual(tuple(isolated[0, 1]), tuple(frame[0, 1]))

    def test_extract_video_source_from_signasl_widget_html(self):
        widget_html = """
        <video>
            <source src="https://player.vimeo.com/external/392173037.sd.mp4?s=test&amp;profile_id=164" type="video/mp4" />
        </video>
        """

        self.assertEqual(
            _extract_video_source_from_widget_html(widget_html),
            "https://player.vimeo.com/external/392173037.sd.mp4?s=test&profile_id=164",
        )

    def test_normalize_remote_url_percent_encodes_spaces_in_signasl_paths(self):
        self.assertEqual(
            _normalize_remote_url("https://media.signbsl.com/videos/asl/mariekatzenbachschool/mp4/help 2.mp4"),
            "https://media.signbsl.com/videos/asl/mariekatzenbachschool/mp4/help%202.mp4",
        )

    def test_signasl_widget_url_uses_exact_quiz_vidref(self):
        self.assertEqual(
            get_signasl_widget_url("hello"),
            "https://embed-api.signasl.org/widgethtml/ns3nvo9mpj?wordhint=hello",
        )
        self.assertEqual(
            get_signasl_widget_url("thank_you"),
            "https://embed-api.signasl.org/widgethtml/pdmmfefdff?wordhint=thank-you",
        )

    def test_build_template_from_signasl_demo_uses_exact_quiz_source(self):
        reference_dir = Path("C:/reference_videos")
        downloaded_video_path = reference_dir / "signasl" / "hello--ns3nvo9mpj.mp4"

        with patch("recognition.compare.download_signasl_reference_video") as mock_download:
            with patch("recognition.compare.save_template_from_video") as mock_save:
                mock_download.return_value = (
                    downloaded_video_path,
                    "https://player.vimeo.com/external/392173037.sd.mp4?s=test&profile_id=164",
                )
                mock_save.return_value = Path("hello.json")

                saved_path = build_template_from_signasl_demo(
                    "hello",
                    overwrite=True,
                    reference_dir=reference_dir,
                )

        self.assertEqual(saved_path, Path("hello.json"))
        mock_download.assert_called_once_with(
            "hello",
            overwrite=True,
            reference_dir=reference_dir,
        )
        mock_save.assert_called_once_with(
            "hello",
            downloaded_video_path,
            overwrite=True,
            source="signasl_vidref:ns3nvo9mpj",
            metadata={
                "signasl_vidref": "ns3nvo9mpj",
                "reference_video_url": "https://player.vimeo.com/external/392173037.sd.mp4?s=test&profile_id=164",
            },
        )

    def test_ensure_template_file_prefers_reference_video_over_synthetic_default(self):
        reference_dir = Path("C:/reference_videos")
        reference_video = reference_dir / "hello.mp4"

        with patch("recognition.compare.build_template_from_signasl_demo") as mock_build_signasl:
            with patch("recognition.compare.get_reference_video_path") as mock_get_reference_video_path:
                mock_build_signasl.return_value = Path("hello.json")
                mock_get_reference_video_path.return_value = reference_video

                saved_path = ensure_template_file(
                    "hello",
                    overwrite=True,
                    allow_synthetic_fallback=False,
                    reference_dir=reference_dir,
                )

        self.assertEqual(saved_path, Path("hello.json"))
        mock_build_signasl.assert_called_once_with("hello", overwrite=True, reference_dir=reference_dir)
        mock_get_reference_video_path.assert_not_called()

    def test_build_sign_templates_command_prefers_exact_signasl_quiz_demo(self):
        reference_dir = Path("C:/reference_videos")
        with patch(
            "recognition.management.commands.build_sign_templates.build_template_from_signasl_demo"
        ) as mock_build_signasl:
            with patch(
                "recognition.management.commands.build_sign_templates.get_reference_video_path"
            ) as mock_get_reference_video_path:
                mock_build_signasl.return_value = Path("hello.json")
                mock_get_reference_video_path.return_value = None

                call_command("build_sign_templates", "--sign", "hello", "--reference-dir", str(reference_dir))

        mock_build_signasl.assert_called_once_with("hello", overwrite=False, reference_dir=reference_dir)
        mock_get_reference_video_path.assert_not_called()

    def test_hello_uses_motion_heavier_score_weights(self):
        self.assertEqual(get_score_weights("hello"), (0.35, 0.15, 0.5))
        self.assertEqual(get_score_weights("thank_you"), (0.5, 0.3, 0.2))

    def test_moving_sign_profiles_use_motion_friendly_scoring_config(self):
        goodbye_config = get_sign_scoring_config("goodbye")
        one_config = get_sign_scoring_config("one")

        self.assertEqual(goodbye_config["motion_weight"], 0.55)
        self.assertEqual(goodbye_config["motion_scale"], 0.3)
        self.assertEqual(goodbye_config["motion_floor"], 28.0)
        self.assertEqual(one_config["motion_weight"], 0.2)
        self.assertEqual(one_config["motion_scale"], 0.22)
        self.assertEqual(one_config["motion_floor"], 35.0)

    def test_hello_template_scores_high_for_matching_sequence(self):
        template = build_synthetic_template("hello")

        comparison = compare_sequence_to_template(template, template, passing_score=70)

        self.assertTrue(comparison["correct"])
        self.assertGreaterEqual(comparison["score"], 95.0)
        self.assertGreaterEqual(comparison["shape_score"], 95.0)
        self.assertEqual(comparison["tracking_data"]["shape_weight"], 0.35)
        self.assertEqual(comparison["tracking_data"]["position_weight"], 0.15)
        self.assertEqual(comparison["tracking_data"]["motion_weight"], 0.5)

    def test_hello_trims_idle_frames_before_motion_scoring(self):
        template = build_synthetic_template("hello")
        padded_sequence = build_synthetic_template("hello")
        lead_in = [dict(frame) for frame in padded_sequence["frames"][:4]]
        lead_out = [dict(frame) for frame in padded_sequence["frames"][-4:]]
        padded_sequence["frames"] = lead_in + padded_sequence["frames"] + lead_out
        padded_sequence["usable_frame_count"] = len(padded_sequence["frames"])

        comparison = compare_sequence_to_template(padded_sequence, template, passing_score=70)

        self.assertTrue(comparison["correct"])
        self.assertGreaterEqual(comparison["score"], 90.0)
        self.assertGreater(comparison["metrics"]["trimmed_usable_frames"], 0)
        self.assertLess(comparison["metrics"]["trimmed_usable_frames"], len(padded_sequence["frames"]))
        self.assertGreater(comparison["metrics"]["user_trimmed_start_index"], 0)
        self.assertLess(comparison["metrics"]["user_trimmed_end_index"], len(padded_sequence["frames"]) - 1)

    def test_goodbye_uses_moving_sign_scoring_values(self):
        template = build_synthetic_template("goodbye")

        comparison = compare_sequence_to_template(template, template, passing_score=70)

        self.assertTrue(comparison["correct"])
        self.assertEqual(comparison["tracking_data"]["motion_weight"], 0.55)
        self.assertEqual(comparison["tracking_data"]["motion_scale"], 0.3)
        self.assertEqual(comparison["tracking_data"]["motion_floor"], 28.0)

    def test_hello_feedback_targets_forehead_when_start_position_is_too_low(self):
        template = build_synthetic_template("hello")
        shifted_sequence = build_synthetic_template("hello")

        for frame in shifted_sequence["frames"]:
            hand_landmarks = np.array(frame["hand_landmarks"], dtype=np.float32)
            hand_center = np.array(frame["hand_center"], dtype=np.float32)
            hand_landmarks[:, 1] += 0.12
            hand_center[1] += 0.12
            frame["hand_landmarks"] = hand_landmarks.tolist()
            frame["hand_center"] = hand_center.tolist()

        comparison = compare_sequence_to_template(shifted_sequence, template, passing_score=90)
        _, feedback_items = build_exercise_feedback("hello", comparison)

        self.assertTrue(any("forehead" in item.lower() for item in feedback_items))

    def test_extended_templates_are_available_for_new_sign_batch(self):
        for sign_name in (
            "goodbye",
            "please",
            "sorry",
            "no",
            "mother",
            "father",
            "brother",
            "sister",
            "friend",
            "red",
            "black",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "blue",
            "green",
            "yellow",
            "white",
            "happy",
            "angry",
            "tired",
            "eat",
            "drink",
            "understand",
            "where",
            "who",
            "water",
            "maybe",
            "what",
            "more",
            "finished",
            "help",
            "stop",
            "wait",
            "when",
            "how",
            "sad",
            "love",
        ):
            self.assertTrue(has_template_support(sign_name), sign_name)
            template = build_synthetic_template(sign_name)
            self.assertEqual(template["exercise"], sign_name)
            self.assertEqual(template["resampled_frame_count"], 30)

    def test_red_feedback_targets_lips_when_start_position_is_wrong(self):
        template = build_synthetic_template("red")
        shifted_sequence = build_synthetic_template("red")

        for frame in shifted_sequence["frames"]:
            hand_landmarks = np.array(frame["hand_landmarks"], dtype=np.float32)
            hand_center = np.array(frame["hand_center"], dtype=np.float32)
            hand_landmarks[:, 0] += 0.20
            hand_center[0] += 0.20
            frame["hand_landmarks"] = hand_landmarks.tolist()
            frame["hand_center"] = hand_center.tolist()

        comparison = compare_sequence_to_template(shifted_sequence, template, passing_score=90)
        _, feedback_items = build_exercise_feedback("red", comparison)

        self.assertTrue(any("lips" in item.lower() for item in feedback_items))

    def test_understand_feedback_targets_temple_when_start_position_is_wrong(self):
        template = build_synthetic_template("understand")
        shifted_sequence = build_synthetic_template("understand")

        for frame in shifted_sequence["frames"]:
            hand_landmarks = np.array(frame["hand_landmarks"], dtype=np.float32)
            hand_center = np.array(frame["hand_center"], dtype=np.float32)
            hand_landmarks[:, 1] += 0.16
            hand_center[1] += 0.16
            frame["hand_landmarks"] = hand_landmarks.tolist()
            frame["hand_center"] = hand_center.tolist()

        comparison = compare_sequence_to_template(shifted_sequence, template, passing_score=90)
        _, feedback_items = build_exercise_feedback("understand", comparison)

        self.assertTrue(any("temple" in item.lower() for item in feedback_items))

    def test_water_feedback_targets_chin_when_start_position_is_wrong(self):
        template = build_synthetic_template("water")
        shifted_sequence = build_synthetic_template("water")

        for frame in shifted_sequence["frames"]:
            hand_landmarks = np.array(frame["hand_landmarks"], dtype=np.float32)
            hand_center = np.array(frame["hand_center"], dtype=np.float32)
            hand_landmarks[:, 1] += 0.15
            hand_center[1] += 0.15
            frame["hand_landmarks"] = hand_landmarks.tolist()
            frame["hand_center"] = hand_center.tolist()

        comparison = compare_sequence_to_template(shifted_sequence, template, passing_score=90)
        _, feedback_items = build_exercise_feedback("water", comparison)

        self.assertTrue(any("chin" in item.lower() for item in feedback_items))

    def test_help_feedback_mentions_both_hands_when_secondary_hand_is_missing(self):
        template = build_synthetic_template("help")
        one_hand_sequence = build_synthetic_template("help")

        for frame in one_hand_sequence["frames"]:
            frame.pop("secondary_handedness", None)
            frame.pop("secondary_hand_landmarks", None)
            frame.pop("secondary_hand_center", None)
            frame.pop("secondary_openness", None)
            frame.pop("secondary_palm_size", None)

        comparison = compare_sequence_to_template(one_hand_sequence, template, passing_score=90)
        _, feedback_items = build_exercise_feedback("help", comparison)

        self.assertTrue(any("both hands" in item.lower() for item in feedback_items))

    def test_sad_feedback_targets_face_when_start_position_is_too_low(self):
        template = build_synthetic_template("sad")
        shifted_sequence = build_synthetic_template("sad")

        for frame in shifted_sequence["frames"]:
            hand_landmarks = np.array(frame["hand_landmarks"], dtype=np.float32)
            hand_center = np.array(frame["hand_center"], dtype=np.float32)
            hand_landmarks[:, 1] += 0.18
            hand_center[1] += 0.18
            frame["hand_landmarks"] = hand_landmarks.tolist()
            frame["hand_center"] = hand_center.tolist()

            secondary_landmarks = np.array(frame["secondary_hand_landmarks"], dtype=np.float32)
            secondary_center = np.array(frame["secondary_hand_center"], dtype=np.float32)
            secondary_landmarks[:, 1] += 0.18
            secondary_center[1] += 0.18
            frame["secondary_hand_landmarks"] = secondary_landmarks.tolist()
            frame["secondary_hand_center"] = secondary_center.tolist()

        comparison = compare_sequence_to_template(shifted_sequence, template, passing_score=90)
        _, feedback_items = build_exercise_feedback("sad", comparison)

        self.assertTrue(any("face" in item.lower() for item in feedback_items))

    def test_tired_feedback_targets_eyes_when_start_position_is_too_low(self):
        template = build_synthetic_template("tired")
        shifted_sequence = build_synthetic_template("tired")

        for frame in shifted_sequence["frames"]:
            hand_landmarks = np.array(frame["hand_landmarks"], dtype=np.float32)
            hand_center = np.array(frame["hand_center"], dtype=np.float32)
            hand_landmarks[:, 1] += 0.18
            hand_center[1] += 0.18
            frame["hand_landmarks"] = hand_landmarks.tolist()
            frame["hand_center"] = hand_center.tolist()

            secondary_landmarks = np.array(frame["secondary_hand_landmarks"], dtype=np.float32)
            secondary_center = np.array(frame["secondary_hand_center"], dtype=np.float32)
            secondary_landmarks[:, 1] += 0.18
            secondary_center[1] += 0.18
            frame["secondary_hand_landmarks"] = secondary_landmarks.tolist()
            frame["secondary_hand_center"] = secondary_center.tolist()

        comparison = compare_sequence_to_template(shifted_sequence, template, passing_score=90)
        _, feedback_items = build_exercise_feedback("tired", comparison)

        self.assertTrue(any("eyes" in item.lower() for item in feedback_items))


class CurriculumRecognitionTests(APITestCase):
    def test_every_letter_has_a_practice_exercise_and_recognizer(self):
        from string import ascii_lowercase
        from lessons.management.commands.seed import build_alphabet_lesson
        from .alphabet_references import _references
        from .compare import load_template

        practices = [ex["expected_sign"] for ex in build_alphabet_lesson()["exercises"]
                     if ex["exercise_type"] == "gesture_practice"]
        self.assertCountEqual(practices, ascii_lowercase)
        labels, _ = _references()
        self.assertEqual(set(labels), set(ascii_lowercase) - set("jz"))
        for letter in "jz":
            self.assertTrue(load_template(letter)["frames"])

    def test_video_gallery_identifies_the_sign_independently_of_the_prompt(self):
        from .compare import load_template, rank_recorded_templates
        from .signasl_sources import SIGNASL_VIDREFS

        for label in SIGNASL_VIDREFS:
            with self.subTest(label=label):
                result = rank_recorded_templates(load_template(label))
                self.assertEqual(result[0]["sign"], label)
        self.assertEqual(rank_recorded_templates({"frames": [], "usable_frame_count": 0}), [])

    def test_motion_letters_require_a_moving_fingertip(self):
        from .compare import load_template, _rank_motion_letters
        for letter in "jz":
            seq = load_template(letter)
            self.assertEqual(_rank_motion_letters(seq)[0]["sign"], letter)
            still = {**seq, "frames": [seq["frames"][10]] * 30}
            self.assertEqual(_rank_motion_letters(still), [])

    def test_motion_letters_with_long_holds_keep_the_full_stroke(self):
        from .compare import _rank_motion_letters, load_template
        from .mediapipe_utils import _signing_bounds

        for letter in "jz":
            with self.subTest(letter=letter):
                frames = load_template(letter)["frames"]
                padded = [frames[0]] * 90 + frames + [frames[-1]] * 90
                start, stop = _signing_bounds(padded)
                self.assertGreater(start, 0)
                self.assertLess(stop, len(padded))
                ranked = _rank_motion_letters({"frames": padded[start:stop], "usable_frame_count": len(padded)})
                self.assertEqual(ranked[0]["sign"], letter)
                self.assertGreaterEqual(ranked[0]["score"], 70)

    def test_sibling_prediction_uses_initial_thumb_placement(self):
        from .compare import compare_video_to_template, load_template
        from .family_signs import sibling_placement

        for actual, other in (("sister", "brother"), ("brother", "sister")):
            sequence = load_template(actual)
            with (
                self.subTest(actual=actual),
                patch.dict(os.environ, {"ASL_USE_WORD_EXAMPLES": "0"}),
                patch("recognition.compare.extract_landmark_sequence_from_video", return_value=sequence),
                patch("recognition.compare.rank_recorded_templates", return_value=[{"sign": other, "score": 65}]),
            ):
                result = compare_video_to_template(BytesIO(), other)
                self.assertEqual(result["detected_sign"], actual)
                self.assertFalse(result["correct"])
                untracked = [dict(frame, face_tracked=False) for frame in sequence["frames"]]
                self.assertIsNone(sibling_placement({**sequence, "frames": untracked}))

    def test_white_requires_a_transition_and_corrects_a_chest_sign_mixup(self):
        from .compare import compare_video_to_template, load_template
        from .white_sign import white_gesture

        white = load_template("white")
        self.assertIs(white_gesture(white), True)
        for index in (4, 17):
            still = {**white, "frames": [white["frames"][index]] * 30}
            self.assertIsNone(white_gesture(still))
        self.assertIsNone(white_gesture({**white, "usable_frame_count": 3}))
        for label in ("please", "sorry", "finished", "more"):
            self.assertIsNot(white_gesture(load_template(label)), True)

        with (
            patch.dict(os.environ, {"ASL_USE_WORD_EXAMPLES": "0"}),
            patch("recognition.compare.extract_landmark_sequence_from_video", return_value=white),
            patch("recognition.compare.rank_recorded_templates",
                  return_value=[{"sign": "sorry", "score": 65}]),
        ):
            for prompt in ("white", "sorry"):
                result = compare_video_to_template(BytesIO(), prompt)
                self.assertEqual(result["detected_sign"], "white")
                self.assertEqual(result["correct"], prompt == "white")

    def test_finished_uses_the_finish_gloss_in_word_ranking(self):
        from .asl_citizen.inference import _gloss_indices
        self.assertEqual(_gloss_indices(["finished", "wait", "sad"], ["WAIT", "FINISH", "SAD"]),
                         [[1], [0], [2]])

    def test_word_can_match_another_signers_form(self):
        import json
        from tempfile import TemporaryDirectory
        from .compare import compare_video_to_template, load_template

        observed = load_template("sorry")
        primary = {**load_template("hello"), "exercise": "sorry"}
        self.assertFalse(compare_sequence_to_template(observed, primary)["correct"])
        with TemporaryDirectory() as root:
            bank = Path(root) / "data/models/asl_citizen_i3d/word_examples.npz"
            bank.parent.mkdir(parents=True)
            np.savez(bank, labels=["sorry"], form_0=np.frombuffer(json.dumps(observed).encode(), np.uint8))
            with (
                self.settings(BASE_DIR=Path(root) / "api"),
                patch.dict(os.environ, {"ASL_USE_WORD_EXAMPLES": "1"}),
                patch("recognition.compare.extract_landmark_sequence_from_video", return_value=observed),
                patch("recognition.compare.load_template", return_value=primary),
                patch("recognition.compare.rank_recorded_templates", return_value=[{"sign": "sorry", "score": 95}]),
            ):
                result = compare_video_to_template(BytesIO(), "sorry")
            self.assertTrue(result["correct"])
            self.assertEqual(result["template_source"], "local_word_examples")

    def test_word_model_abstention_keeps_weak_gallery_guess_out_of_results(self):
        from io import BytesIO
        from .compare import compare_video_to_template, load_template
        seq = load_template("hello")
        with (
            patch.dict(os.environ, {"ASL_USE_WORD_EXAMPLES": "1"}),
            patch("recognition.compare.extract_landmark_sequence_from_video", return_value=seq),
            patch("recognition.compare.rank_recorded_templates", return_value=[{"sign": "red", "score": 61}]),
            patch("recognition.asl_citizen.inference.rank_word_examples", return_value=[]),
        ):
            result = compare_video_to_template(BytesIO(), "hello")
        self.assertIsNone(result["detected_sign"])
        self.assertEqual(result["candidates"], [])
        self.assertFalse(result["correct"])

    def test_word_pose_uses_the_signers_handshape_and_path(self):
        from .asl_citizen.word_pose import pose_descriptor
        from .compare import load_template
        hello = load_template("hello")
        descriptor = pose_descriptor(hello)
        self.assertTrue(np.isfinite(descriptor).all())
        self.assertFalse(np.allclose(descriptor, pose_descriptor(load_template("sorry"))))
        self.assertIsNone(pose_descriptor({"frames": [], "usable_frame_count": 0}))

    def test_parent_sign_fallback_checks_thumb_location_independently_of_prompt(self):
        from .compare import load_template
        from lessons.sign_verifier import verify_sign

        for actual, expected in (
            ("mother", "mother"), ("father", "father"), ("father", "mother"),
            ("mother", "father"), ("water", "mother"), ("thank_you", "mother"),
            ("red", "mother"),
        ):
            with (
                self.subTest(actual=actual, expected=expected),
                patch.dict(os.environ, {"ASL_USE_WORD_EXAMPLES": "1"}),
                patch("recognition.compare.extract_landmark_sequence_from_video",
                      return_value=load_template(actual)),
                patch("recognition.compare.rank_recorded_templates", return_value=[]),
                patch("recognition.asl_citizen.inference.rank_word_examples",
                      return_value=[{"sign": "mother", "score": 58}] if actual == "red" else []),
            ):
                result = verify_sign(BytesIO(), expected)
                detected = actual if actual in {"mother", "father"} else None
                self.assertEqual(result["detected_sign"], detected)
                self.assertEqual(result["correct"], actual == expected)

    def test_face_hand_descriptor_uses_only_tracked_face_anchors(self):
        from .asl_citizen.word_pose import face_hand_descriptor
        from .compare import load_template

        sequence = load_template("mother")
        self.assertIsNotNone(face_hand_descriptor(sequence))
        estimated = {**sequence, "frames": [{**frame, "face_tracked": False}
                                            for frame in sequence["frames"]]}
        self.assertIsNone(face_hand_descriptor(estimated))
