import React from 'react';
import { Platform, Text, View } from 'react-native';
import { WebView } from 'react-native-webview';
import type { VerifyResult } from '../../lib/auth-api';
import { getVidref } from '../../lib/signasl-map';
import { formatSignText, formatPercent } from './format';
import { styles } from './styles';

export function ExerciseCard({ attempt }: { attempt: any }) {
  const isQuiz = attempt.exercise?.exercise_type === 'quiz';
  return (
    <View style={styles.card}>
      <Text style={styles.prompt}>
        {attempt.exercise?.prompt || (isQuiz ? 'Watch the Sign Demo' : 'Practice this sign')}
      </Text>
      <Text style={styles.cardBody}>{attempt.exercise?.instructions}</Text>
      {!isQuiz && (
        <Text style={styles.targetSign}>
          Sign: <Text style={styles.targetSignValue}>{formatSignText(attempt.exercise?.expected_sign)}</Text>
        </Text>
      )}
    </View>
  );
}

export function SignAslVideo({ expectedSign }: { expectedSign: string }) {
  const vidref = getVidref(expectedSign);

  if (!vidref) {
    return (
      <View style={styles.videoPreviewCard}>
        <Text style={styles.videoPreviewEyebrow}>Sign Demo</Text>
        <Text style={styles.videoPreviewCue}>No video available for this sign yet.</Text>
      </View>
    );
  }

  const html = `<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    html, body { background: #1F2924; width: 100%; height: 100%; overflow: hidden; }
    body { display: flex; justify-content: center; align-items: flex-start; }
    .signasldata-embed { width: 100%; border: none; }
  </style>
</head>
<body>
  <blockquote class="signasldata-embed" data-vidref="${vidref}"></blockquote>
  <script async src="https://embed.signasl.org/widgets.js" charset="utf-8"></script>
</body>
</html>`;

  if (Platform.OS === 'web') {
    return (
      <View style={{ width: 420, alignSelf: 'center', height: 270, overflow: 'hidden', borderRadius: 20 }}>
        {/* @ts-ignore */}
        <iframe srcDoc={html} style={{ width: 420, height: 520, border: 'none', display: 'block', marginTop: -110 }} />
      </View>
    );
  }

  return (
    <View style={styles.signAslClip}>
      <WebView
        source={{ html }}
        style={styles.signAslWebView}
        scrollEnabled={false}
        allowsInlineMediaPlayback
        mediaPlaybackRequiresUserAction={false}
        javaScriptEnabled
        originWhitelist={['*']}
      />
    </View>
  );
}

export function PredictionCard({ result }: { result: VerifyResult }) {
  const alternatives = (result.candidates ?? []).filter(
    (candidate) => candidate.sign !== result.detected_sign
  );

  return (
    <View style={styles.predictionCard}>
      <Text style={styles.predictionEyebrow}>Model Prediction</Text>
      <Text style={styles.predictionSign}>
        {result.detected_sign || 'No clear match'}
      </Text>
      {result.detected_sign && Number(result.confidence) > 0 && <Text style={styles.predictionConfidence}>
        {result.recognition_method ? 'Reference similarity' : 'Confidence'} {formatPercent(result.confidence)}
      </Text>}

      {alternatives.length > 0 ? (
        <View style={styles.alternativePredictions}>
          <Text style={styles.alternativeTitle}>Other guesses</Text>
          {alternatives.slice(0, 2).map((candidate) => (
            <View
              key={`${candidate.sign}-${candidate.class_index ?? candidate.model_label ?? 'candidate'}`}
              style={styles.alternativeRow}
            >
              <Text style={styles.alternativeSign}>{candidate.sign}</Text>
              <Text style={styles.alternativeScore}>{formatPercent(candidate.score)}</Text>
            </View>
          ))}
        </View>
      ) : null}
    </View>
  );
}

export function ScoresCard({ attempt }: { attempt: any }) {
  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>Scores</Text>
      {attempt.accuracy_score != null && (
        <ScoreRow label="Accuracy" value={attempt.accuracy_score} />
      )}
      {attempt.speed_score != null && (
        <ScoreRow label="Speed" value={attempt.speed_score} />
      )}
      {attempt.handshape_score != null && (
        <ScoreRow label="Handshape" value={attempt.handshape_score} />
      )}
      {attempt.score != null && (
        <ScoreRow label="Overall" value={attempt.score} bold />
      )}
    </View>
  );
}

function ScoreRow({ label, value, bold }: { label: string; value: unknown; bold?: boolean }) {
  return (
    <View style={styles.scoreRow}>
      <Text style={[styles.scoreLabel, bold && styles.scoreLabelBold]}>{label}</Text>
      <Text style={[styles.scoreValue, bold && styles.scoreValueBold]}>
        {formatPercent(value, 1)}
      </Text>
    </View>
  );
}

export function FeedbackCard({ attempt }: { attempt: any }) {
  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>Coach Feedback</Text>
      <Text style={styles.cardBody}>{attempt.coach_summary}</Text>
      {attempt.feedback_items?.map((item: string, i: number) => (
        <Text key={i} style={styles.feedbackItem}>• {item}</Text>
      ))}
    </View>
  );
}
