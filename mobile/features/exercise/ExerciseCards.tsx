import React from 'react';
import { Platform, Text, View } from 'react-native';
import { WebView } from 'react-native-webview';
import { getVidref } from '../../lib/signasl-map';
import { formatSignText } from './format';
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

export function FeedbackCard({ attempt }: { attempt: any }) {
  const hasPercentage = (value: string) => /\d+(?:\.\d+)?\s*%/.test(value);
  const summary =
    typeof attempt.coach_summary === 'string' && !hasPercentage(attempt.coach_summary)
      ? attempt.coach_summary
      : '';
  const feedbackItems = Array.isArray(attempt.feedback_items)
    ? attempt.feedback_items.filter(
        (item: unknown): item is string => typeof item === 'string' && !hasPercentage(item)
      )
    : [];

  if (!summary && feedbackItems.length === 0) {
    return null;
  }

  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>Coach Feedback</Text>
      {summary ? <Text style={styles.cardBody}>{summary}</Text> : null}
      {feedbackItems.map((item, i) => (
        <Text key={i} style={styles.feedbackItem}>• {item}</Text>
      ))}
    </View>
  );
}
