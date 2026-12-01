import { useRouter } from 'expo-router';
import { useSQLiteContext } from 'expo-sqlite';
import { useCallback, useState } from 'react';
import { ActivityIndicator, StyleSheet, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { RecordButton } from '@/components/RecordButton';
import { ThemedText } from '@/components/themed-text';
import { Waveform } from '@/components/Waveform';
import { useRecording } from '@/hooks/use-recording';
import { useSpeciesSync } from '@/hooks/use-species-sync';
import { useTheme } from '@/hooks/use-theme';
import { predictBirdCall } from '@/lib/api';
import { getBackendUrl } from '@/lib/db';
import { saveRecordingPermanently } from '@/lib/media-storage';
import { setPendingResult } from '@/lib/pending-result';

export default function ListenScreen() {
  const theme = useTheme();
  const router = useRouter();
  const db = useSQLiteContext();
  useSpeciesSync();

  const [processing, setProcessing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const handleComplete = useCallback(
    async (uri: string) => {
      setProcessing(true);
      setErrorMessage(null);
      try {
        const [backendUrl, permanentAudioUri] = await Promise.all([
          getBackendUrl(db),
          saveRecordingPermanently(uri),
        ]);
        const response = await predictBirdCall(backendUrl, permanentAudioUri);
        setPendingResult({ response, permanentAudioUri });
        router.push('/result');
      } catch (e) {
        setErrorMessage(e instanceof Error ? e.message : 'Something went wrong identifying that call.');
      } finally {
        setProcessing(false);
      }
    },
    [db, router],
  );

  const { state, secondsRemaining, totalSeconds, levels, error, start, cancel } = useRecording(handleComplete);
  const isRecording = state === 'recording' || state === 'stopping';
  const progress = isRecording ? 1 - secondsRemaining / totalSeconds : 0;

  const handlePress = () => {
    if (isRecording) {
      cancel();
    } else {
      start();
    }
  };

  const statusText = processing
    ? 'Analyzing...'
    : isRecording
      ? 'Listening...'
      : 'Tap to identify a bird call';

  return (
    <SafeAreaView style={[styles.container, { backgroundColor: theme.background }]} edges={['top', 'bottom']}>
      <View style={styles.header}>
        <ThemedText type="title" style={styles.title}>
          Tweeter
        </ThemedText>
        <ThemedText themeColor="textSecondary" style={styles.subtitle}>
          Point your phone at the call and tap Listen
        </ThemedText>
      </View>

      <View style={styles.center}>
        <Waveform levels={isRecording ? levels : null} active={isRecording} />

        <View style={styles.buttonArea}>
          {processing ? (
            <ActivityIndicator size="large" color={theme.accent} />
          ) : (
            <RecordButton state={state} progress={progress} onPress={handlePress} />
          )}
        </View>

        <ThemedText themeColor="textSecondary" style={styles.status}>
          {statusText}
        </ThemedText>

        {(error || errorMessage) && (
          <ThemedText themeColor="text" style={[styles.error, { backgroundColor: theme.backgroundElement }]}>
            {error ?? errorMessage}
          </ThemedText>
        )}
      </View>

      <View style={styles.footer} />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: { paddingHorizontal: 24, paddingTop: 12, gap: 4, alignItems: 'center' },
  title: { fontSize: 34, lineHeight: 38, textAlign: 'center' },
  subtitle: { textAlign: 'center' },
  center: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 28, paddingHorizontal: 24 },
  buttonArea: { height: 176, alignItems: 'center', justifyContent: 'center' },
  status: { fontSize: 16 },
  error: {
    marginTop: 8,
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 12,
    textAlign: 'center',
    maxWidth: 320,
  },
  footer: { height: 24 },
});
