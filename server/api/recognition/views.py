import io
import logging
import os

from rest_framework import permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView

from .alphabet_cnn import get_alphabet_cnn_predictor
from .alphabet_references import reference_prediction
from .alphabet_clip import get_alphabet_clip_predictor
from .alphabet_feedback import analyze_asl_landmarks, build_alphabet_response, _normalize_expected_letter
from .exceptions import RecognitionConfigurationError, RecognitionDependencyError
from .hand_detection import detect_hand_landmarks
from .serializers import RecognitionHealthSerializer
from .services import get_recognition_service

logger = logging.getLogger(__name__)

class RecognitionHealthView(APIView):
    permission_classes = (permissions.AllowAny,)

    def get(self, request):
        service = get_recognition_service()
        serializer = RecognitionHealthSerializer(service.health())
        return Response(serializer.data)


class AlphabetPredictView(APIView):
    """
    POST /api/recognition/alphabet/predict/
    Accepts multipart/form-data with an 'image' field.
    Returns the predicted ASL letter via hand-landmark analysis.
    """

    def _predict_alphabet(self, image, landmarks):
        backend = os.getenv("ASL_ALPHABET_CLASSIFIER", "auto").strip().lower()
        if backend == "rules":
            return analyze_asl_landmarks(landmarks)

        # Older installs selected "cnn" for the bundled ResNet, which collapses
        # to E on camera photos. Use a CNN only for an explicitly supplied model.
        use_custom_cnn = backend == "cnn" and bool(os.getenv("ASL_ALPHABET_CNN_MODEL_DIR"))
        if not use_custom_cnn:
            matched = reference_prediction(landmarks, image.size)
            if matched:
                matched["landmark_analysis"] = analyze_asl_landmarks(landmarks)["analysis"]
                return matched
        try:
            predictor = get_alphabet_cnn_predictor() if use_custom_cnn else get_alphabet_clip_predictor()
            if predictor.is_available:
                prediction = predictor.predict(image, landmarks=landmarks)
                return {
                    "predicted_letter": prediction.predicted_letter,
                    "confidence": prediction.confidence,
                    "top_predictions": prediction.top_predictions,
                    "analysis": prediction.analysis,
                    "landmark_analysis": analyze_asl_landmarks(landmarks)["analysis"],
                }
        except RecognitionDependencyError:
            raise
        except Exception as exc:
            if not use_custom_cnn:
                raise RecognitionDependencyError("Could not load or run the local alphabet CLIP model.") from exc
            logger.exception("Alphabet CNN prediction failed; falling back to landmark rules")

        return analyze_asl_landmarks(landmarks)

    def post(self, request):
        image_file = request.FILES.get('image')
        if not image_file:
            return Response({'detail': 'No image provided.'}, status=status.HTTP_400_BAD_REQUEST)

        try:
            try:
                from PIL import Image, ImageOps, UnidentifiedImageError
            except ImportError as exc:
                raise RecognitionDependencyError(
                    "Pillow is required to process uploaded images. Install pillow in your backend environment."
                ) from exc

            raw_bytes = image_file.read()
            try:
                raw = Image.open(io.BytesIO(raw_bytes))
            except UnidentifiedImageError:
                return Response(
                    {'detail': 'The uploaded file is not a supported image.'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            image = ImageOps.exif_transpose(raw).convert('RGB')

            landmarks = detect_hand_landmarks(image)

            if landmarks is None:
                return Response(
                    {'detail': 'No hand detected in the image. Make sure your hand is clearly visible.'},
                    status=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )

            expected_letter = _normalize_expected_letter(request.data.get("expected_letter"))
            if expected_letter in {"j", "z"}:
                return Response(
                    {"detail": f"{expected_letter.upper()} uses movement and requires video practice."},
                    status=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )
            prediction = self._predict_alphabet(image, landmarks)
            letter = prediction["predicted_letter"]

            if not letter:
                return Response(
                    {'detail': 'Could not identify the hand sign clearly enough. Try a clearer handshape or a slightly different angle.'},
                    status=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )

            return Response(build_alphabet_response(prediction, expected_letter=expected_letter))

        except (RecognitionDependencyError, RecognitionConfigurationError) as exc:
            logger.warning("Alphabet prediction unavailable: %s", exc)
            return Response(
                {'detail': str(exc)},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except Exception as exc:
            logger.exception("Unexpected alphabet prediction failure")
            return Response(
                {'detail': f'Prediction failed: {exc}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
