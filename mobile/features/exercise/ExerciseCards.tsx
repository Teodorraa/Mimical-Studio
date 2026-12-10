import React from 'react';
import { Pressable, Text, View } from 'react-native';
import Svg, { Path } from 'react-native-svg';
import { getVidref } from '../../lib/signasl-map';
import { ResizeMode, Video } from 'expo-av';
import { getReferenceVideoUrl } from '../../lib/auth-api';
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
  const uri = getReferenceVideoUrl(expectedSign);
  const [failedUri, setFailedUri] = React.useState<string | null>(null);

  if (!expectedSign || failedUri === uri) {
    return (
      <View style={styles.videoPreviewCard}>
        <Text style={styles.videoPreviewEyebrow}>Sign Demo</Text>
        <Text style={styles.videoPreviewCue}>The video could not be loaded.</Text>
        {expectedSign && <Text accessibilityRole="button" style={styles.videoPreviewCue} onPress={() => setFailedUri(null)}>Retry</Text>}
      </View>
    );
  }

  return (
    <Video
      key={uri}
      source={{ uri }}
      style={styles.signAslClip}
      videoStyle={{ width: '100%', height: '100%' }}
      resizeMode={ResizeMode.CONTAIN}
      useNativeControls
      shouldPlay
      isMuted
      isLooping
      onError={() => setFailedUri(uri)}
    />
  );
}

export function PracticeDemo({ sign }: { sign: string }) {
  const [expanded, setExpanded] = React.useState(false);
  if (!getVidref(sign)) return null;

  return (
    <View style={styles.demoCard}>
      <Pressable
        accessibilityRole="button"
        accessibilityLabel={`${expanded ? 'Hide' : 'Watch'} demo for ${formatSignText(sign)}`}
        accessibilityState={{ expanded }}
        onPress={() => setExpanded(!expanded)}
        style={({ pressed }) => [styles.demoToggle, pressed && styles.demoPressed]}
      >
        <View style={styles.demoPlay}>
          <Svg width={20} height={20} viewBox="0 0 24 24">
            <Path d="M8 5L19 12L8 19Z" fill="#fff" />
          </Svg>
        </View>
        <View style={styles.demoLabel}>
          <Text style={styles.demoTitle}>{expanded ? 'Hide demo' : 'Watch demo'}</Text>
          <Text style={styles.demoSign}>{formatSignText(sign)}</Text>
        </View>
        <Svg width={18} height={18} viewBox="0 0 24 24">
          <Path d={expanded ? 'M6 15L12 9L18 15' : 'M6 9L12 15L18 9'}
            fill="none" stroke="#455A70" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" />
        </Svg>
      </Pressable>
      {expanded && <SignAslVideo expectedSign={sign} />}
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
