import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  ActivityIndicator,
  Alert,
  ScrollView,
  SafeAreaView,
  Platform,
} from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';
import { Audio } from 'expo-av';
import { Redirect, useRouter, useLocalSearchParams } from 'expo-router';
import { useAuth } from '../../context/auth-context';
import {
  getAttemptDetail,
  createAttempt,
  submitAttempt,
  verifySign,
  verifySignWeb,
  getMyAttempts,
  predictAlphabetPhoto,
  predictAlphabetPhotoWeb,
  AlphabetPrediction,
  VerifyResult,
} from '../../lib/auth-api';
import { palette } from '../../constants/colors';
import { ScreenBackButton } from '../../components/screen-back-button';

import { parseExerciseQueue, parseQueueIndex, normalizeSignText, formatSignText, toNumericValue, formatPercent, isAlphabetDetectionError, getAlphabetDetectionWarning } from './format';
import { ExerciseCard, SignAslVideo, PredictionCard, ScoresCard, FeedbackCard } from './ExerciseCards';
import { styles } from './styles';

type Phase = 'idle' | 'recording' | 'uploading' | 'results';
type QuizPhase = 'answering' | 'results';
type SelfieSegmentationInstance = {
  setOptions: (options: Record<string, unknown>) => void;
  onResults: (callback: (results: any) => void) => void;
  send: (input: { image: HTMLVideoElement }) => Promise<void>;
  close?: () => void;
};

declare global {
  interface Window {
    SelfieSegmentation?: new (config: { locateFile: (file: string) => string }) => SelfieSegmentationInstance;
  }
}

export default function Exercise() {
  const router = useRouter();
  const { id, isLastExercise, exerciseQueue, queueIndex, failedQueue } = useLocalSearchParams<{
    id: string;
    isLastExercise?: string;
    exerciseQueue?: string;
    queueIndex?: string;
    failedQueue?: string;
  }>();
  const { auth, isHydrating, updateUserStats } = useAuth();

  const [attempt, setAttempt] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>('idle');
  const [result, setResult] = useState<VerifyResult | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  // Quiz mode state
  const [quizPhase, setQuizPhase] = useState<QuizPhase>('answering');
  const [quizAnswer, setQuizAnswer] = useState('');
  const [quizCorrect, setQuizCorrect] = useState(false);

  // Alphabet photo mode state
  const [alphabetPrediction, setAlphabetPrediction] = useState<AlphabetPrediction | null>(null);
  const [alphabetCaptureNotice, setAlphabetCaptureNotice] = useState<string | null>(null);
  const [isWebCameraReady, setIsWebCameraReady] = useState(Platform.OS !== 'web');

  const [permission, requestPermission] = useCameraPermissions();
  const cameraRef = useRef<CameraView | null>(null);

  // Web-specific recording refs
  const webVideoRef = useRef<any>(null);
  const webCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const webStreamRef = useRef<MediaStream | null>(null);
  const webRecorderRef = useRef<MediaRecorder | null>(null);
  const webChunksRef = useRef<Blob[]>([]);
  const webSegmentationRef = useRef<SelfieSegmentationInstance | null>(null);
  const webSegmentationFrameRef = useRef<number | null>(null);
  const webSegmentationBusyRef = useRef(false);
  const webBlurFrameSeenRef = useRef(false);
  const [previewRatio, setPreviewRatio] = useState(4 / 3);
  const [isWebBlurPreviewReady, setIsWebBlurPreviewReady] = useState(false);
  const [webBlurRestartKey, setWebBlurRestartKey] = useState(0);

  const attachWebVideoRef = useCallback((node: HTMLVideoElement | null) => {
    webVideoRef.current = node;
    setIsWebCameraReady(false);
    setIsWebBlurPreviewReady(false);
    webBlurFrameSeenRef.current = false;

    if (node && webStreamRef.current) {
      node.srcObject = webStreamRef.current;
      node.play?.().catch(() => {});
    }
  }, []);

  const updatePreviewRatio = useCallback(() => {
    const video = webVideoRef.current as HTMLVideoElement | null;
    if (video?.videoWidth && video.videoHeight) {
      setPreviewRatio(Math.max(1, video.videoWidth / video.videoHeight));
    }
  }, []);

  const handleWebCameraPlayable = useCallback(() => {
    updatePreviewRatio();
    setIsWebCameraReady(true);
    setIsWebBlurPreviewReady(false);
    webBlurFrameSeenRef.current = false;
    setWebBlurRestartKey((value) => value + 1);
  }, [updatePreviewRatio]);

  const waitForWebVideoReady = useCallback((video: HTMLVideoElement) => {
    if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
      setIsWebCameraReady(true);
      return Promise.resolve();
    }

    setIsWebCameraReady(false);

    return new Promise<void>((resolve, reject) => {
      let finished = false;

      const cleanup = () => {
        if (finished) return;
        finished = true;
        window.clearTimeout(timeoutId);
        video.removeEventListener('loadedmetadata', tryResolve);
        video.removeEventListener('canplay', tryResolve);
        video.removeEventListener('playing', tryResolve);
      };

      const tryResolve = () => {
        if (video.videoWidth > 0 && video.videoHeight > 0) {
          setIsWebCameraReady(true);
          cleanup();
          resolve();
        }
      };

      const timeoutId = window.setTimeout(() => {
        cleanup();
        reject(new Error('Camera is still starting. Please wait a moment and try again.'));
      }, 2500);

      video.addEventListener('loadedmetadata', tryResolve);
      video.addEventListener('canplay', tryResolve);
      video.addEventListener('playing', tryResolve);
      video.play?.().catch(() => {});
      tryResolve();
    });
  }, []);

  useEffect(() => {
    if (Platform.OS !== 'web') return;
    navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false })
      .then(stream => {
        webStreamRef.current = stream;
        if (webVideoRef.current) {
          webVideoRef.current.srcObject = stream;
          webVideoRef.current.play?.().catch(() => {});
        }
      })
      .catch(() => {});
    return () => { webStreamRef.current?.getTracks().forEach(t => t.stop()); };
  }, []);

  useEffect(() => {
    if (Platform.OS !== 'web' || !isWebCameraReady || !webVideoRef.current) return;
    let cancelled = false;
    let blurWatchdogId: number | null = null;

    const ensureSelfieSegmentation = async () => {
      if (window.SelfieSegmentation) {
        return window.SelfieSegmentation;
      }

      await new Promise<void>((resolve, reject) => {
        const scriptEl = document.createElement('script');
        scriptEl.src = 'https://cdn.jsdelivr.net/npm/@mediapipe/selfie_segmentation/selfie_segmentation.js';
        scriptEl.async = true;
        scriptEl.onload = () => resolve();
        scriptEl.onerror = () => reject(new Error('Failed to load background blur model.'));
        document.body.appendChild(scriptEl);
      });

      return window.SelfieSegmentation;
    };

    const startPreviewBlur = async () => {
      try {
        setIsWebBlurPreviewReady(false);
        webBlurFrameSeenRef.current = false;
        const SegmentationCtor = await ensureSelfieSegmentation();
        if (cancelled || !SegmentationCtor) return;

        webSegmentationRef.current?.close?.();
        webSegmentationRef.current = null;

        const segmentation = new SegmentationCtor({
          locateFile: (file: string) => `https://cdn.jsdelivr.net/npm/@mediapipe/selfie_segmentation/${file}`,
        });
        segmentation.setOptions({ modelSelection: 1 });
        segmentation.onResults((results: any) => {
          const video = webVideoRef.current as HTMLVideoElement | null;
          const canvas = webCanvasRef.current;
          if (!video || !canvas || !results?.segmentationMask) {
            return;
          }

          const width = video.videoWidth || 720;
          const height = video.videoHeight || 960;
          if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
          }

          const context = canvas.getContext('2d');
          if (!context) return;

          context.save();
          context.clearRect(0, 0, width, height);
          context.translate(width, 0);
          context.scale(-1, 1);
          context.drawImage(results.segmentationMask, 0, 0, width, height);
          context.globalCompositeOperation = 'source-in';
          context.filter = 'none';
          context.drawImage(video, 0, 0, width, height);
          context.globalCompositeOperation = 'destination-over';
          context.filter = 'blur(18px)';
          context.drawImage(video, 0, 0, width, height);
          context.restore();

          webBlurFrameSeenRef.current = true;
          setIsWebBlurPreviewReady(true);
        });

        webSegmentationRef.current = segmentation;

        const render = async () => {
          const video = webVideoRef.current as HTMLVideoElement | null;
          if (cancelled || !video) return;

          if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0 && !webSegmentationBusyRef.current) {
            webSegmentationBusyRef.current = true;
            try {
              await segmentation.send({ image: video });
            } catch {
              setIsWebBlurPreviewReady(false);
            } finally {
              webSegmentationBusyRef.current = false;
            }
          }

          webSegmentationFrameRef.current = window.requestAnimationFrame(() => {
            void render();
          });
        };

        void render();

        blurWatchdogId = window.setTimeout(() => {
          if (!cancelled && !webBlurFrameSeenRef.current) {
            setWebBlurRestartKey((value) => value + 1);
          }
        }, 1800);
      } catch {
        setIsWebBlurPreviewReady(false);
      }
    };

    void startPreviewBlur();

    return () => {
      cancelled = true;
      if (blurWatchdogId != null) {
        window.clearTimeout(blurWatchdogId);
      }
      if (webSegmentationFrameRef.current != null) {
        window.cancelAnimationFrame(webSegmentationFrameRef.current);
        webSegmentationFrameRef.current = null;
      }
      webSegmentationRef.current?.close?.();
      webSegmentationRef.current = null;
    };
  }, [isWebCameraReady, webBlurRestartKey]);

  const playSound = useCallback(async (type: 'correct' | 'fail' | 'lesson_complete') => {
    const sources = {
      correct: require('../../assets/sounds/correct.mp3'),
      fail: require('../../assets/sounds/fail.mp3'),
      lesson_complete: require('../../assets/sounds/lesson_complete.mp3'),
    };
    try {
      const { sound } = await Audio.Sound.createAsync(sources[type]);
      await sound.playAsync();
      sound.setOnPlaybackStatusUpdate(status => {
        if (status.isLoaded && status.didJustFinish) sound.unloadAsync();
      });
    } catch {}
  }, []);

  useEffect(() => {
    if (!auth || !id) return;
    const fetchAttempt = async () => {
      try {
        setLoading(true);
        const data = await getAttemptDetail(parseInt(id));
        setAttempt(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load exercise');
      } finally {
        setLoading(false);
      }
    };
    fetchAttempt();
  }, [auth, id]);

  const startRecording = async () => {
    if (Platform.OS === 'web') {
      const stream = webStreamRef.current;
      if (!stream) return;
      setPhase('recording');
      const recorder = new MediaRecorder(stream);
      webRecorderRef.current = recorder;
      webChunksRef.current = [];
      recorder.ondataavailable = (e: BlobEvent) => {
        if (e.data.size > 0) webChunksRef.current.push(e.data);
      };
      recorder.onstop = async () => {
        const blob = new Blob(webChunksRef.current, { type: 'video/webm' });
        setPhase('uploading');
        try {
          const res = await verifySignWeb(attempt.id, blob);
          setResult(res);
          setPhase('results');
          playSound(res.is_correct ? 'correct' : 'fail');
        } catch {
          setPhase('idle');
          Alert.alert('Error', 'Failed to process video. Please try again.');
        }
      };
      recorder.start();
      setTimeout(() => { if (recorder.state === 'recording') recorder.stop(); }, 10000);
      return;
    }

    if (!cameraRef.current) return;
    setPhase('recording');
    try {
      const video = await cameraRef.current.recordAsync({ maxDuration: 10 });
      if (video?.uri) {
        setPhase('uploading');
        const res = await verifySign(attempt.id, video.uri);
        setResult(res);
        setPhase('results');
        playSound(res.is_correct ? 'correct' : 'fail');
      } else {
        setPhase('idle');
      }
    } catch (err) {
      setPhase('idle');
      const message = err instanceof Error ? err.message : 'Failed to process video. Please try again.';
      Alert.alert('Error', message);
    }
  };

  const stopRecording = () => {
    if (Platform.OS === 'web') {
      webRecorderRef.current?.stop();
      return;
    }
    cameraRef.current?.stopRecording();
  };

  const retryRecording = () => {
    setResult(null);
    setPhase('idle');
  };

  const takeAlphabetPhoto = async () => {
    if (Platform.OS === 'web') {
      const video = webVideoRef.current as HTMLVideoElement | null;
      if (!video) {
        setAlphabetCaptureNotice('The camera preview is not ready yet. Please wait a moment and try again.');
        Alert.alert('Camera unavailable', 'The camera preview is not ready yet. Please try again.');
        return;
      }
      setPhase('uploading');
      setAlphabetCaptureNotice(null);
      try {
        await waitForWebVideoReady(video);
        const expectedSign = attempt.exercise?.expected_sign ?? '';
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext('2d')!.drawImage(video, 0, 0);
        const blob = await new Promise<Blob>((resolve, reject) => {
          canvas.toBlob((capturedBlob) => {
            if (capturedBlob) {
              resolve(capturedBlob);
              return;
            }
            reject(new Error('Failed to capture a frame from the camera.'));
          }, 'image/jpeg', 0.9);
        });
        const prediction = await predictAlphabetPhotoWeb(blob, expectedSign);
        setAlphabetPrediction(prediction);
        setAlphabetCaptureNotice(null);
        setPhase('results');
        playSound(prediction.predicted_letter === expectedSign ? 'correct' : 'fail');
      } catch (err) {
        setPhase('idle');
        const message = err instanceof Error ? err.message : 'Failed to process photo. Please try again.';
        setAlphabetCaptureNotice(
          isAlphabetDetectionError(message)
            ? getAlphabetDetectionWarning(message)
            : message
        );
        Alert.alert(
          isAlphabetDetectionError(message) ? 'No sign detected' : 'Try again',
          isAlphabetDetectionError(message) ? getAlphabetDetectionWarning(message) : message
        );
      }
      return;
    }
    if (!cameraRef.current) return;
    setPhase('uploading');
    setAlphabetCaptureNotice(null);
    try {
      const photo = await cameraRef.current.takePictureAsync({ quality: 0.8 });
      if (photo?.uri) {
        const expectedSign = attempt.exercise?.expected_sign ?? '';
        const prediction = await predictAlphabetPhoto(photo.uri, expectedSign);
        setAlphabetPrediction(prediction);
        setAlphabetCaptureNotice(null);
        setPhase('results');
        playSound(prediction.predicted_letter === expectedSign ? 'correct' : 'fail');
      } else {
        setPhase('idle');
      }
    } catch (err) {
      setPhase('idle');
      const msg = err instanceof Error ? err.message : 'Failed to process photo. Please try again.';
      setAlphabetCaptureNotice(
        isAlphabetDetectionError(msg)
          ? getAlphabetDetectionWarning(msg)
          : msg
      );
      Alert.alert(
        isAlphabetDetectionError(msg) ? 'No sign detected' : 'Try again',
        isAlphabetDetectionError(msg) ? getAlphabetDetectionWarning(msg) : msg
      );
    }
  };

  const retryAlphabetPhoto = () => {
    setAlphabetPrediction(null);
    setAlphabetCaptureNotice(null);
    setPhase('idle');
  };

  const handleAlphabetSubmit = async () => {
    if (!alphabetPrediction) return;
    const expectedSign = attempt.exercise?.expected_sign ?? '';
    const isCorrect = alphabetPrediction.is_correct ?? alphabetPrediction.predicted_letter === expectedSign;
    const confidence = alphabetPrediction.confidence;
    setIsSubmitting(true);
    try {
      const saved = await submitAttempt(attempt.id, {
        status: 'completed',
        accuracy_score: alphabetPrediction.accuracy_score ?? (isCorrect ? 100 : 0),
        speed_score: 100,
        handshape_score: alphabetPrediction.handshape_score ?? (isCorrect ? 100 : 0),
        detected_sign: alphabetPrediction.predicted_letter,
        coach_summary: alphabetPrediction.coach_summary ?? (
          isCorrect
            ? `Correct! The model recognized "${alphabetPrediction.predicted_letter.toUpperCase()}" with ${confidence.toFixed(0)}% confidence.`
            : `The model saw "${alphabetPrediction.predicted_letter.toUpperCase()}" instead of "${expectedSign.toUpperCase()}". Try adjusting your hand position and lighting.`
        ),
        feedback_items: alphabetPrediction.feedback_items ?? [],
        completed_at: new Date().toISOString(),
      });
      if (saved.total_xp != null && saved.streak != null) {
        updateUserStats(saved.total_xp, saved.streak);
      }
      await advanceOrExit(isCorrect);
    } catch {
      Alert.alert('Error', 'Failed to save results. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleSubmit = async () => {
    if (!result) return;
    setIsSubmitting(true);
    try {
      const saved = await submitAttempt(attempt.id, {
        status: 'completed',
        accuracy_score: result.accuracy_score,
        speed_score: result.speed_score,
        handshape_score: result.handshape_score,
        detected_sign: result.detected_sign,
        coach_summary: result.coach_summary,
        feedback_items: result.feedback_items,
        completed_at: new Date().toISOString(),
      });
      if (saved.total_xp != null && saved.streak != null) {
        updateUserStats(saved.total_xp, saved.streak);
      }
      await advanceOrExit(result.is_correct);
    } catch (err) {
      Alert.alert('Error', 'Failed to save results. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const advanceOrExit = async (isCorrect: boolean) => {
    const queue = parseExerciseQueue(exerciseQueue);
    const idx = parseQueueIndex(queueIndex);

    if (queue.length === 0 || idx < 0) {
      router.back();
      return;
    }

    // Accumulate failed exercise IDs across the queue pass
    const currentFailed = parseExerciseQueue(failedQueue);
    const currentExerciseId = queue[idx];
    const updatedFailed = isCorrect
      ? currentFailed
      : currentFailed.includes(currentExerciseId)
        ? currentFailed
        : [...currentFailed, currentExerciseId];

    const isLastInQueue = idx >= queue.length - 1;

    if (!isLastInQueue) {
      // Advance to next exercise
      const nextExerciseId = queue[idx + 1];
      const nextAttempt = await createAttempt(nextExerciseId);
      router.replace({
        pathname: `/exercise/${nextAttempt.id}`,
        params: {
          exerciseQueue,
          queueIndex: String(idx + 1),
          failedQueue: updatedFailed.join(','),
        },
      });
    } else if (updatedFailed.length > 0) {
      // End of queue but there were failures — re-run failed exercises
      const firstFailedId = updatedFailed[0];
      const retryAttempt = await createAttempt(firstFailedId);
      router.replace({
        pathname: `/exercise/${retryAttempt.id}`,
        params: {
          exerciseQueue: updatedFailed.join(','),
          queueIndex: '0',
          failedQueue: '',
        },
      });
    } else {
      // All done, no failures
      await playSound('lesson_complete');
      router.back();
    }
  };

  const handleQuizSubmit = async () => {
    if (!quizAnswer.trim()) {
      Alert.alert('Error', 'Please enter an answer');
      return;
    }
    const correct =
      normalizeSignText(quizAnswer) ===
      normalizeSignText(attempt.exercise?.expected_sign);
    setQuizCorrect(correct);
    setQuizPhase('results');
    playSound(correct ? 'correct' : 'fail');
  };

  const handleQuizSave = async () => {
    setIsSubmitting(true);
    try {
      const saved = await submitAttempt(attempt.id, {
        status: 'completed',
        accuracy_score: quizCorrect ? 100 : 0,
        detected_sign: quizAnswer.trim(),
        completed_at: new Date().toISOString(),
      });
      if (saved.total_xp != null && saved.streak != null) {
        updateUserStats(saved.total_xp, saved.streak);
      }
      await advanceOrExit(quizCorrect);
    } catch {
      Alert.alert('Error', 'Failed to save results. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  if (isHydrating) {
    return (
      <View style={styles.center}>
        <ActivityIndicator size="large" color={palette.text} />
        <Text style={styles.loadingText}>Loading exercise...</Text>
      </View>
    );
  }

  if (!auth) {
    return <Redirect href="/signup" />;
  }

  if (loading) {
    return (
      <View style={styles.center}>
        <ActivityIndicator size="large" color={palette.text} />
        <Text style={styles.loadingText}>Loading exercise...</Text>
      </View>
    );
  }

  if (error || !attempt) {
    return (
      <View style={styles.center}>
        <ScreenBackButton fallbackHref="/home" style={styles.inlineBackButton} />
        <Text style={styles.errorText}>{error || 'Exercise not found'}</Text>
      </View>
    );
  }

  const isQuiz = attempt.exercise?.exercise_type === 'quiz';
  const isAlphabetExercise = !isQuiz && /^[a-ik-y]$/i.test(attempt.exercise?.expected_sign ?? '');

  // Already completed
  if (attempt.status !== 'in_progress') {
    return (
      <SafeAreaView style={styles.container}>
        <ScrollView contentContainerStyle={styles.scroll}>
          <ScreenBackButton fallbackHref="/home" />
          <Text style={styles.title}>Exercise Complete</Text>
          <ExerciseCard attempt={attempt} />
          {attempt.accuracy_score !== null && <ScoresCard attempt={attempt} />}
          {attempt.coach_summary && <FeedbackCard attempt={attempt} />}
          <TouchableOpacity style={styles.btn} onPress={() => router.back()}>
            <Text style={styles.btnText}>Back to Lesson</Text>
          </TouchableOpacity>
        </ScrollView>
      </SafeAreaView>
    );
  }

  // Camera permission denied
  if (!isQuiz && permission && !permission.granted) {
    return (
      <View style={styles.center}>
        <ScreenBackButton fallbackHref="/home" style={styles.inlineBackButton} />
        <Text style={styles.errorText}>Camera access is required to practice signs.</Text>
        <TouchableOpacity style={styles.btn} onPress={requestPermission}>
          <Text style={styles.btnText}>Allow Camera</Text>
        </TouchableOpacity>
      </View>
    );
  }

  if (isQuiz) {
    return (
      <SafeAreaView style={styles.container}>
        <ScrollView contentContainerStyle={styles.scroll} bounces={false}>
          <ScreenBackButton fallbackHref="/home" />
          <ExerciseCard attempt={attempt} />

          <SignAslVideo expectedSign={attempt.exercise?.expected_sign ?? ''} />

          {quizPhase === 'answering' && (
            <>
              <Text style={styles.hint}>Watch the gesture above and type what it means</Text>
              <TextInput
                style={styles.quizInput}
                placeholder="Type the phrase or word..."
                placeholderTextColor={palette.text + '88'}
                value={quizAnswer}
                onChangeText={setQuizAnswer}
                autoCapitalize="none"
              />
              <TouchableOpacity style={styles.btn} onPress={handleQuizSubmit}>
                <Text style={styles.btnText}>Check Answer</Text>
              </TouchableOpacity>
            </>
          )}

          {quizPhase === 'results' && (
            <>
              <View style={[styles.resultBanner, quizCorrect ? styles.bannerPass : styles.bannerFail]}>
                <Text style={styles.resultIcon}>{quizCorrect ? '✓' : '✗'}</Text>
                <View>
                  <Text style={styles.resultTitle}>{quizCorrect ? 'Correct!' : 'Not quite'}</Text>
                  {!quizCorrect && (
                    <Text style={styles.resultSub}>
                      Answer: {formatSignText(attempt.exercise?.expected_sign)}
                    </Text>
                  )}
                </View>
              </View>

              <View style={styles.resultActions}>
                <TouchableOpacity
                  style={styles.retryBtn}
                  onPress={() => { setQuizAnswer(''); setQuizPhase('answering'); }}
                >
                  <Text style={styles.retryBtnText}>Try Again</Text>
                </TouchableOpacity>
                <TouchableOpacity
                  style={[styles.btn, styles.submitBtn, isSubmitting && styles.btnDisabled]}
                  onPress={handleQuizSave}
                  disabled={isSubmitting}
                >
                  <Text style={styles.btnText}>{isSubmitting ? 'Saving...' : 'Continue'}</Text>
                </TouchableOpacity>
              </View>
            </>
          )}
        </ScrollView>
      </SafeAreaView>
    );
  }

  // ── Alphabet photo mode ────────────────────────────────────────────────────
  if (isAlphabetExercise) {
    const expectedSign = attempt.exercise?.expected_sign ?? '';
    const isCorrect = alphabetPrediction?.predicted_letter === expectedSign;
    const isAlphabetCaptureDisabled =
      phase !== 'idle' || (Platform.OS === 'web' && !isWebCameraReady);

    return (
      <SafeAreaView style={styles.container}>
        <ScrollView contentContainerStyle={styles.scroll} bounces={false}>
          <ScreenBackButton fallbackHref="/home" />
          <ExerciseCard attempt={attempt} />

          {phase !== 'results' && (
            <View style={[styles.cameraWrapper, Platform.OS === 'web' && [styles.cameraWrapperWeb, { aspectRatio: previewRatio }]]}>
              {Platform.OS === 'web' ? (
                <>
                  {/* Hidden raw stream used for recording/capture; canvas shows the processed preview. */}
                  {/* @ts-ignore */}
                  <video
                    ref={attachWebVideoRef}
                    autoPlay
                    muted
                    playsInline
                    onResize={updatePreviewRatio}
                    onLoadedMetadata={handleWebCameraPlayable}
                    onLoadedData={handleWebCameraPlayable}
                    onCanPlay={handleWebCameraPlayable}
                    onPlaying={handleWebCameraPlayable}
                    style={
                      isWebBlurPreviewReady
                        ? { position: 'absolute', width: 1, height: 1, opacity: 0, pointerEvents: 'none' }
                        : { width: '100%', height: '100%', objectFit: 'contain', transform: 'scaleX(-1)' }
                    }
                  />
                  {/* @ts-ignore */}
                  <canvas
                    ref={webCanvasRef}
                    style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                  />
                </>
              ) : (
                <CameraView ref={cameraRef} style={styles.camera} ratio="4:3" facing="front" />
              )}
              {phase === 'uploading' && (
                <View style={styles.uploadingOverlay}>
                  <ActivityIndicator size="large" color={palette.background} />
                  <Text style={styles.uploadingText}>Analysing your sign...</Text>
                </View>
              )}
            </View>
          )}

          {phase === 'idle' && (
            <>
              <TouchableOpacity
                style={[styles.recordBtn, isAlphabetCaptureDisabled && styles.captureBtnDisabled]}
                onPress={takeAlphabetPhoto}
                disabled={isAlphabetCaptureDisabled}
              >
                <View style={styles.photoBtnInner} />
              </TouchableOpacity>
              <Text style={styles.hint}>
                {Platform.OS === 'web' && !isWebCameraReady
                  ? 'Camera is warming up...'
                  : `Hold up the letter "${expectedSign.toUpperCase()}" and tap to take a photo`}
              </Text>
              {alphabetCaptureNotice ? (
                <Text style={styles.alphabetCaptureNotice}>{alphabetCaptureNotice}</Text>
              ) : null}
            </>
          )}

          {phase === 'results' && alphabetPrediction && (
            <>
              <View style={[styles.resultBanner, isCorrect ? styles.bannerPass : styles.bannerFail]}>
                <Text style={styles.resultIcon}>{isCorrect ? '✓' : '✗'}</Text>
                <View>
                  <Text style={styles.resultTitle}>{isCorrect ? 'Correct!' : 'Not quite'}</Text>
                  <Text style={styles.resultSub}>
                    Detected: {alphabetPrediction.predicted_letter.toUpperCase()} ({formatPercent(alphabetPrediction.confidence)})
                  </Text>
                </View>
              </View>

              <View style={styles.predictionCard}>
                <Text style={styles.predictionEyebrow}>Model Prediction</Text>
                <Text style={styles.predictionSign}>{alphabetPrediction.predicted_letter.toUpperCase()}</Text>
                <Text style={styles.predictionConfidence}>{alphabetPrediction.analysis?.summary === 'reference_handshape' ? 'Reference similarity' : 'Confidence'} {formatPercent(alphabetPrediction.confidence)}</Text>
                {alphabetPrediction.coach_summary ? (
                  <Text style={styles.predictionSummary}>{alphabetPrediction.coach_summary}</Text>
                ) : null}
                {alphabetPrediction.top_predictions.length > 1 && (
                  <View style={styles.alternativePredictions}>
                    <Text style={styles.alternativeTitle}>Other guesses</Text>
                    {alphabetPrediction.top_predictions.slice(1).map((p) => (
                      <View key={p.letter} style={styles.alternativeRow}>
                        <Text style={styles.alternativeSign}>{p.letter.toUpperCase()}</Text>
                        <Text style={styles.alternativeScore}>{formatPercent(p.confidence)}</Text>
                      </View>
                    ))}
                  </View>
                )}
                {alphabetPrediction.feedback_items && alphabetPrediction.feedback_items.length > 0 ? (
                  <View style={styles.feedbackList}>
                    {alphabetPrediction.feedback_items.map((item, index) => (
                      <Text key={`${item}-${index}`} style={styles.predictionFeedbackItem}>• {item}</Text>
                    ))}
                  </View>
                ) : null}
              </View>

              <View style={styles.resultActions}>
                <TouchableOpacity style={styles.retryBtn} onPress={retryAlphabetPhoto}>
                  <Text style={styles.retryBtnText}>Try Again</Text>
                </TouchableOpacity>
                <TouchableOpacity
                  style={[styles.btn, styles.submitBtn, isSubmitting && styles.btnDisabled]}
                  onPress={handleAlphabetSubmit}
                  disabled={isSubmitting}
                >
                  <Text style={styles.btnText}>{isSubmitting ? 'Saving...' : 'Continue'}</Text>
                </TouchableOpacity>
              </View>
            </>
          )}
        </ScrollView>
      </SafeAreaView>
    );
  }

  // ── Normal video mode ──────────────────────────────────────────────────────
  return (
    <SafeAreaView style={styles.container}>
      <ScrollView contentContainerStyle={styles.scroll} bounces={false}>
        <ScreenBackButton fallbackHref="/home" />
        {/* Exercise prompt */}
        <ExerciseCard attempt={attempt} />

        {/* Camera + controls */}
        {phase !== 'results' && (
          <View style={[styles.cameraWrapper, Platform.OS === 'web' && [styles.cameraWrapperWeb, { aspectRatio: previewRatio }]]}>
            {Platform.OS === 'web' ? (
              <>
                {/* @ts-ignore */}
                <video
                  ref={attachWebVideoRef}
                  autoPlay
                  muted
                  playsInline
                  onResize={updatePreviewRatio}
                  onLoadedMetadata={handleWebCameraPlayable}
                  onLoadedData={handleWebCameraPlayable}
                  onCanPlay={handleWebCameraPlayable}
                  onPlaying={handleWebCameraPlayable}
                  style={
                    isWebBlurPreviewReady
                      ? { position: 'absolute', width: 1, height: 1, opacity: 0, pointerEvents: 'none' }
                      : { width: '100%', height: '100%', objectFit: 'contain', transform: 'scaleX(-1)' }
                  }
                />
                {/* @ts-ignore */}
                <canvas
                  ref={webCanvasRef}
                  style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                />
              </>
            ) : (
              <CameraView ref={cameraRef} style={styles.camera} ratio="4:3" facing="front" mode="video" />
            )}

            {/* Recording indicator */}
            {phase === 'recording' && (
              <View style={styles.recordingBadge}>
                <View style={styles.recordingDot} />
                <Text style={styles.recordingText}>Recording...</Text>
              </View>
            )}

            {/* Uploading overlay */}
            {phase === 'uploading' && (
              <View style={styles.uploadingOverlay}>
                <ActivityIndicator size="large" color={palette.background} />
                <Text style={styles.uploadingText}>Analysing your sign...</Text>
              </View>
            )}
          </View>
        )}

        {/* Record / Stop button */}
        {phase === 'idle' && (
          <TouchableOpacity style={styles.recordBtn} onPress={startRecording}>
            <View style={styles.recordBtnInner} />
          </TouchableOpacity>
        )}
        {phase === 'recording' && (
          <TouchableOpacity style={styles.stopBtn} onPress={stopRecording}>
            <View style={styles.stopBtnInner} />
          </TouchableOpacity>
        )}
        {phase === 'idle' && (
          <Text style={styles.hint}>
            Tap the button and sign "{attempt.exercise?.expected_sign}"
          </Text>
        )}
        {phase === 'recording' && (
          <Text style={styles.hint}>Tap to stop (max 10 seconds)</Text>
        )}

        {/* Results */}
        {phase === 'results' && result && (
          <>
            <View style={[styles.resultBanner, result.is_correct ? styles.bannerPass : styles.bannerFail]}>
              <Text style={styles.resultIcon}>{result.is_correct ? '✓' : '✗'}</Text>
              <View>
                <Text style={styles.resultTitle}>
                  {result.is_correct ? 'Sign recognized!' : result.detected_sign ? 'Different sign detected' : 'Try another recording'}
                </Text>
                {result.detected_sign ? (
                  <Text style={styles.resultSub}>
                    Detected: {result.detected_sign}
                    {(toNumericValue(result.confidence) ?? 0) > 0 ? ` (${formatPercent(result.confidence)})` : ''}
                  </Text>
                ) : null}
              </View>
            </View>

            <PredictionCard result={result} />

            {result.coach_summary ? (
              <View style={styles.card}>
                <Text style={styles.cardTitle}>Coach Feedback</Text>
                <Text style={styles.cardBody}>{result.coach_summary}</Text>
                {result.feedback_items.length > 0 && (
                  <View style={styles.feedbackList}>
                    {result.feedback_items.map((item, i) => (
                      <Text key={i} style={styles.feedbackItem}>• {item}</Text>
                    ))}
                  </View>
                )}
              </View>
            ) : null}

            <View style={styles.resultActions}>
              <TouchableOpacity style={styles.retryBtn} onPress={retryRecording}>
                <Text style={styles.retryBtnText}>Try Again</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.btn, styles.submitBtn, isSubmitting && styles.btnDisabled]}
                onPress={handleSubmit}
                disabled={isSubmitting}
              >
                <Text style={styles.btnText}>{isSubmitting ? 'Saving...' : 'Continue'}</Text>
              </TouchableOpacity>
            </View>
          </>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}
