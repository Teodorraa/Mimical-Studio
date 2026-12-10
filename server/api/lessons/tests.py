from datetime import datetime
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework import status
from rest_framework.authtoken.models import Token
from rest_framework.test import APITestCase

from users.models import User

from .models import Attempt, Exercise, Lesson, UserLessonProgress


class VerifySignApiTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="tester",
            email="tester@example.com",
            password="MimicalPass123!",
        )
        token = Token.objects.create(user=self.user)
        self.client.credentials(HTTP_AUTHORIZATION=f"Token {token.key}")

        self.lesson = Lesson.objects.create(
            title="Greetings",
            description="Practice greetings.",
            difficulty="beginner",
            sign_language="ASL",
            estimated_duration_minutes=5,
            is_published=True,
        )
        self.exercise = Exercise.objects.create(
            lesson=self.lesson,
            title="Hello",
            prompt="Sign hello",
            instructions="Wave with your dominant hand.",
            expected_sign="hello",
            order=1,
            repetitions_target=1,
            passing_score=70,
        )
        self.attempt = Attempt.objects.create(user=self.user, exercise=self.exercise)

    def test_streak_uses_sofia_days_and_counts_a_saved_attempt_once(self):
        def at(instant):
            return patch("django.utils.timezone.now", return_value=datetime.fromisoformat(instant))

        def complete(attempt, sign="hello"):
            response = self.client.patch(f"/api/attempts/{attempt.pk}/",
                                         {"status": "completed", "detected_sign": sign}, format="json")
            self.assertEqual(response.status_code, 200)
            return response.data

        def new_attempt():
            return Attempt.objects.create(user=self.user, exercise=self.exercise)

        with at("2026-12-10T21:59:00+00:00"):  # 23:59 in Sofia
            self.assertEqual(complete(self.attempt)["streak"], 1)
        with at("2026-12-10T22:01:00+00:00"):
            replay = complete(self.attempt)
            self.assertEqual((replay["streak"], replay["total_xp"]), (1, 20))
            self.assertFalse(self.client.get("/api/auth/me/streak/").data["practiced_today"])
            self.assertEqual(complete(new_attempt(), "sorry")["streak"], 1)
            self.assertEqual(complete(new_attempt())["streak"], 2)
            self.assertEqual(complete(new_attempt())["streak"], 2)
        with at("2026-12-12T19:00:00+00:00"):
            self.assertTrue(self.client.get("/api/auth/me/streak/").data["at_risk"])
        with at("2026-12-12T22:01:00+00:00"):
            self.assertEqual(self.client.get("/api/auth/me/streak/").data["streak"], 0)
            self.assertEqual(self.client.get("/api/auth/me/").data["streak"], 0)
            self.assertEqual(complete(new_attempt())["streak"], 1)

    @patch("lessons.views.verify_sign")
    def test_verify_endpoint_returns_model_output(self, mock_verify_sign):
        mock_verify_sign.return_value = {
            "exercise": "hello",
            "is_correct": True,
            "correct": True,
            "score": 90.0,
            "confidence": 91.5,
            "detected_sign": "hello",
            "accuracy_score": 90.0,
            "handshape_score": 93.0,
            "speed_score": 100.0,
            "coach_summary": "Great job!",
            "feedback_items": [],
            "template_path": "recognition/templates_landmarks/hello.json",
            "template_source": "signasl_vidref:ns3nvo9mpj",
            "template_signasl_vidref": "ns3nvo9mpj",
            "template_reference_video_url": "https://player.vimeo.com/external/392173037.sd.mp4",
        }

        video = SimpleUploadedFile("sign.mp4", b"fake-video", content_type="video/mp4")
        response = self.client.post(
            f"/api/attempts/{self.attempt.id}/verify/",
            {"video": video},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["detected_sign"], "hello")
        self.assertEqual(response.data["template_source"], "signasl_vidref:ns3nvo9mpj")
        mock_verify_sign.assert_called_once()
        called_video, called_expected_sign = mock_verify_sign.call_args.args
        self.assertEqual(called_video.name, video.name)
        self.assertEqual(called_expected_sign, self.exercise.expected_sign)
        self.assertEqual(
            mock_verify_sign.call_args.kwargs,
            {
                "lesson_id": self.lesson.id,
                "passing_score": self.exercise.passing_score,
            },
        )

    def test_verify_endpoint_requires_video(self):
        response = self.client.post(
            f"/api/attempts/{self.attempt.id}/verify/",
            {},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data["detail"], "No video provided.")

    @patch.dict("os.environ", {"ASL_CITIZEN_SECOND_OPINION": "1"})
    @patch("recognition.asl_citizen.inference.predict_video")
    @patch("lessons.views.verify_sign")
    def test_video_second_opinion_preserves_grade_and_rewinds_upload(self, verify, predict):
        def grade(video, *args, **kwargs):
            video.read()
            return {"correct": True, "score": 91.0}

        def second_opinion(video):
            self.assertEqual(video.read(), b"clip")
            return [{"gloss": "WHY", "confidence": 34.0}]

        verify.side_effect = grade
        predict.side_effect = second_opinion
        response = self.client.post(
            f"/api/attempts/{self.attempt.id}/verify/",
            {"video": SimpleUploadedFile("sign.mp4", b"clip", content_type="video/mp4")},
            format="multipart",
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.data["correct"])
        self.assertEqual(response.data["score"], 91.0)
        self.assertEqual(response.data["asl_citizen_candidates"][0]["gloss"], "WHY")

    @patch("recognition.services.get_recognition_service")
    @patch("lessons.sign_verifier.extract_video_frames")
    def test_classifier_cannot_award_credit_without_tracking(self, extract, service):
        from types import SimpleNamespace
        from .sign_verifier import _verify_with_classifier

        extract.return_value = [object()]
        service.return_value.predict_frames.return_value = SimpleNamespace(
            predicted_sign="hello", confidence=0.99, candidates=[],
            tracking_data={"frames_with_landmarks": 0},
        )
        result = _verify_with_classifier(object(), "hello")
        self.assertFalse(result["correct"])
        self.assertIsNone(result["detected_sign"])
        for key in ("score", "confidence", "handshape_score", "speed_score"):
            self.assertEqual(result[key], 0.0)


    @patch("lessons.sign_verifier.compare_video_to_template")
    def test_recognized_video_passes_and_saves_without_form_grade(self, compare):
        sign = self.attempt.exercise.expected_sign
        compare.return_value = {
            "exercise": sign, "detected_sign": sign, "correct": False, "score": 46,
            "candidates": [{"sign": sign, "score": 62}], "recognition_method": "i3d_word_examples",
            "tracking_data": {"frames_with_landmarks": 18, "frames_received": 20},
            "metrics": {"usable_frames": 18, "start_anchor_distance": 0.6, "hand_openness": 2.0},
        }
        response = self.client.post(
            f"/api/attempts/{self.attempt.id}/verify/",
            {"video": SimpleUploadedFile("sign.mp4", b"clip", content_type="video/mp4")},
            format="multipart",
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.data["is_correct"])
        self.assertTrue(any("forehead" in tip for tip in response.data["feedback_items"]))
        self.assertNotIn("%", response.data["coach_summary"])
        self.assertTrue(all("%" not in tip for tip in response.data["feedback_items"]))
        fields = ("accuracy_score", "handshape_score", "speed_score", "detected_sign", "feedback_items")
        payload = {field: response.data[field] for field in fields}
        saved = self.client.patch(f"/api/attempts/{self.attempt.id}/",
                                  {"status": "completed", **payload}, format="json")
        self.assertEqual(saved.status_code, 200)
        self.attempt.refresh_from_db()
        self.assertEqual(self.attempt.score, 100)
        self.assertIsNone(self.attempt.handshape_score)
        self.assertEqual(self.attempt.feedback_items, payload["feedback_items"])

    @patch("lessons.sign_verifier.compare_video_to_template")
    def test_landmark_match_survives_form_grade_and_close_runner_up(self, compare):
        from .sign_verifier import verify_sign
        compare.return_value = {
            "exercise": "hello", "detected_sign": "hello", "correct": False,
            "candidates": [{"sign": "hello", "score": 78}, {"sign": "sorry", "score": 77}],
            "recognition_method": "landmark_sequence",
            "tracking_data": {"frames_with_landmarks": 16}, "metrics": {},
        }
        for prompt, accepted in [("hello", True), ("sorry", False)]:
            result = verify_sign(object(), prompt)
            self.assertEqual(result["detected_sign"], "hello")
            self.assertEqual(result["is_correct"], accepted)

    @patch("recognition.compare.extract_landmark_sequence_from_video")
    def test_untracked_recording_has_no_prediction_or_credit(self, extract):
        from .sign_verifier import verify_sign
        extract.return_value = {"frames": [], "usable_frame_count": 0, "frame_count_original": 20}
        result = verify_sign(object(), "hello")
        self.assertIsNone(result["detected_sign"])
        self.assertFalse(result["is_correct"])
        self.assertEqual(result["score"], 0)
        self.assertIn("track your hands", result["coach_summary"])

    def test_wrong_detected_sign_cannot_earn_completion_credit(self):
        response = self.client.patch(
            f"/api/attempts/{self.attempt.id}/",
            {"status": "completed", "detected_sign": "sorry", "accuracy_score": 85,
             "handshape_score": 90, "speed_score": 95},
            format="json",
        )
        self.assertEqual(response.status_code, 200)
        self.attempt.refresh_from_db()
        self.user.refresh_from_db()
        self.assertEqual(self.attempt.score, 0)
        self.assertEqual(self.user.xp, 0)
        self.assertFalse(
            UserLessonProgress.objects.get(user=self.user, lesson=self.lesson).is_completed
        )

    def test_correct_sign_earns_credit_without_a_score_threshold(self):
        response = self.client.patch(
            f"/api/attempts/{self.attempt.id}/",
            {"status": "completed", "detected_sign": "hello", "accuracy_score": 5,
             "handshape_score": 5, "speed_score": 5},
            format="json",
        )
        self.assertEqual(response.status_code, 200)
        self.attempt.refresh_from_db()
        self.user.refresh_from_db()
        self.assertEqual(self.attempt.score, 100)
        self.assertEqual(self.user.xp, 20)
        self.assertTrue(
            UserLessonProgress.objects.get(user=self.user, lesson=self.lesson).is_completed
        )


class QuizReferenceVideoTests(APITestCase):
    def test_quiz_player_can_load_and_seek_in_bundled_video(self):
        url = "/api/reference-videos/thank_you.mp4"
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "video/mp4")
        clip = b"".join(response.streaming_content)
        self.assertEqual(clip[4:8], b"ftyp")
        partial = self.client.get(url, HTTP_RANGE="bytes=8-31")
        self.assertEqual(partial.status_code, 206)
        self.assertEqual(partial["Content-Range"], f"bytes 8-31/{len(clip)}")
        self.assertEqual(partial.content, clip[8:32])
        self.assertEqual(self.client.head(url)["Content-Length"], str(len(clip)))
        self.assertEqual(self.client.get(url, HTTP_RANGE=f"bytes={len(clip)}-").status_code, 416)
        self.assertEqual(self.client.get("/api/reference-videos/unknown.mp4").status_code, 404)
