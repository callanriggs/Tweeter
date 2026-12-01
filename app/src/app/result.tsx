import { Image } from 'expo-image';
import { useRouter } from 'expo-router';
import { useSQLiteContext } from 'expo-sqlite';
import { useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { CelebrationEffect } from '@/components/CelebrationEffect';
import { RarityBadge } from '@/components/RarityBadge';
import { ThemedText } from '@/components/themed-text';
import { useTheme } from '@/hooks/use-theme';
import { addSighting, getSpeciesMetadata, hasBeenFoundBefore, type SpeciesMetadata } from '@/lib/db';
import { saveSpectrogram } from '@/lib/media-storage';
import { takePendingResult, type PendingResult } from '@/lib/pending-result';

export default function ResultScreen() {
  const theme = useTheme();
  const router = useRouter();
  const db = useSQLiteContext();

  const [pending] = useState<PendingResult | null>(() => takePendingResult());
  const [species, setSpecies] = useState<SpeciesMetadata | null>(null);
  const [firstFind, setFirstFind] = useState(false);
  const [ready, setReady] = useState(false);

  const isConfident = pending?.response.confident ?? false;

  useEffect(() => {
    // Not confident this was any known species -- nothing gets saved to the collection.
    // A closed-set classifier can't say "none of these"; that judgment call is exactly
    // what the confidence gate exists for, so we honor it here rather than recording a
    // guess as if it were a real sighting.
    if (!pending || !isConfident) return;
    (async () => {
      const name = pending.response.top_prediction.species;
      const [meta, alreadyFound] = await Promise.all([
        getSpeciesMetadata(db, name),
        hasBeenFoundBefore(db, name),
      ]);
      setSpecies(meta);
      setFirstFind(!alreadyFound);

      const spectrogramPath = saveSpectrogram(pending.response.call_analysis.spectrogram_png_base64);
      await addSighting(db, {
        speciesName: name,
        confidence: pending.response.top_prediction.confidence,
        audioPath: pending.permanentAudioUri,
        dominantFrequencyHz: pending.response.call_analysis.dominant_frequency_hz,
        pattern: pending.response.call_analysis.pattern,
        spectrogramPath,
      });
      setReady(true);
    })();
  }, [pending, isConfident, db]);

  if (!pending) {
    return (
      <SafeAreaView style={[styles.container, styles.center, { backgroundColor: theme.background }]}>
        <ThemedText themeColor="textSecondary">No recent identification to show.</ThemedText>
        <Pressable onPress={() => router.back()} style={styles.doneButton}>
          <ThemedText themeColor="accent">Close</ThemedText>
        </Pressable>
      </SafeAreaView>
    );
  }

  if (!isConfident) {
    return (
      <SafeAreaView style={[styles.container, styles.center, { backgroundColor: theme.background }]}>
        <ThemedText style={styles.noMatchEmoji}>🤔</ThemedText>
        <ThemedText type="title" style={styles.noMatchTitle}>
          No confident match
        </ThemedText>
        <ThemedText themeColor="textSecondary" style={styles.noMatchBody}>
          That didn't sound like any of the 38 species I know — could be a person talking,
          background noise, or a bird I haven't learned yet. Try getting a bit closer to
          the call, or in a quieter moment.
        </ThemedText>
        <Pressable
          style={[styles.primaryButton, styles.noMatchButton, { backgroundColor: theme.accent }]}
          onPress={() => router.replace('/(tabs)')}>
          <ThemedText themeColor="background" type="smallBold">
            Try Again
          </ThemedText>
        </Pressable>
      </SafeAreaView>
    );
  }

  const { top_prediction, alternatives, call_analysis, duration_sec } = pending.response;
  const rarity = species?.rarity ?? 'Common';

  return (
    <SafeAreaView style={[styles.container, { backgroundColor: theme.background }]} edges={['top', 'bottom']}>
      {ready && <CelebrationEffect rarity={rarity} firstFind={firstFind} />}

      <ScrollView contentContainerStyle={styles.scrollContent}>
        <View style={styles.photoWrap}>
          {species?.image_url ? (
            <Image
              source={{ uri: species.image_url }}
              style={styles.photo}
              contentFit="cover"
              contentPosition="top"
              transition={200}
            />
          ) : (
            <View style={[styles.photo, styles.photoPlaceholder, { backgroundColor: theme.backgroundElement }]} />
          )}
        </View>

        <View style={styles.headerBlock}>
          {!ready ? (
            <ActivityIndicator color={theme.accent} style={{ marginBottom: 8 }} />
          ) : (
            <RarityBadge rarity={rarity} size="large" />
          )}
          <ThemedText type="title" style={styles.name}>
            {top_prediction.species}
          </ThemedText>
          {species?.scientific_name && (
            <ThemedText themeColor="textSecondary" style={styles.scientificName}>
              {species.scientific_name}
            </ThemedText>
          )}
          {firstFind && ready && (
            <ThemedText themeColor="accent" style={styles.firstFindTag}>
              ✨ New discovery
            </ThemedText>
          )}
        </View>

        {species?.bio && (
          <View style={styles.section}>
            <ThemedText type="smallBold" themeColor="textSecondary" style={styles.sectionLabel}>
              ABOUT
            </ThemedText>
            <ThemedText style={styles.bio}>{species.bio}</ThemedText>
          </View>
        )}

        <View style={styles.section}>
          <ThemedText type="smallBold" themeColor="textSecondary" style={styles.sectionLabel}>
            YOUR RECORDING
          </ThemedText>
          <View style={[styles.spectrogramCard, { backgroundColor: theme.backgroundElement }]}>
            <Image
              source={{ uri: `data:image/png;base64,${call_analysis.spectrogram_png_base64}` }}
              style={styles.spectrogram}
              contentFit="cover"
            />
          </View>
          <View style={styles.statsRow}>
            <Stat label="Duration" value={`${call_analysis.duration_sec.toFixed(1)}s`} />
            <Stat label="Dominant pitch" value={`${(call_analysis.dominant_frequency_hz / 1000).toFixed(1)} kHz`} />
            <Stat label="Pattern" value={call_analysis.pattern} />
          </View>
        </View>

        <View style={styles.section}>
          <ThemedText type="smallBold" themeColor="textSecondary" style={styles.sectionLabel}>
            CONFIDENCE
          </ThemedText>
          <ConfidenceBar label={top_prediction.species} value={top_prediction.confidence} accent />
          {alternatives.slice(0, 3).map((alt) => (
            <ConfidenceBar key={alt.species} label={alt.species} value={alt.confidence} />
          ))}
          <ThemedText themeColor="textSecondary" style={styles.durationNote}>
            Listened for {duration_sec.toFixed(0)}s
          </ThemedText>
        </View>
      </ScrollView>

      <View style={styles.buttonRow}>
        <Pressable
          style={[styles.secondaryButton, { borderColor: theme.backgroundSelected }]}
          onPress={() => router.replace('/(tabs)')}>
          <ThemedText>Listen Again</ThemedText>
        </Pressable>
        <Pressable
          style={[styles.primaryButton, { backgroundColor: theme.accent }]}
          onPress={() => router.replace('/(tabs)/gallery')}>
          <ThemedText themeColor="background" type="smallBold">
            View in Gallery
          </ThemedText>
        </Pressable>
      </View>
    </SafeAreaView>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.stat}>
      <ThemedText type="smallBold">{value}</ThemedText>
      <ThemedText themeColor="textSecondary" style={styles.statLabel}>
        {label}
      </ThemedText>
    </View>
  );
}

function ConfidenceBar({ label, value, accent }: { label: string; value: number; accent?: boolean }) {
  const theme = useTheme();
  return (
    <View style={styles.confidenceRow}>
      <ThemedText style={styles.confidenceLabel} numberOfLines={1}>
        {label}
      </ThemedText>
      <View style={[styles.confidenceTrack, { backgroundColor: theme.backgroundElement }]}>
        <View
          style={[
            styles.confidenceFill,
            { width: `${Math.max(4, value * 100)}%`, backgroundColor: accent ? theme.accent : theme.textSecondary },
          ]}
        />
      </View>
      <ThemedText themeColor="textSecondary" style={styles.confidenceValue}>
        {Math.round(value * 100)}%
      </ThemedText>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  center: { alignItems: 'center', justifyContent: 'center', gap: 16, paddingHorizontal: 32 },
  noMatchEmoji: { fontSize: 48 },
  noMatchTitle: { fontSize: 26, textAlign: 'center' },
  noMatchBody: { fontSize: 15, lineHeight: 22, textAlign: 'center' },
  noMatchButton: { flex: 0, alignSelf: 'center', paddingHorizontal: 32, marginTop: 8 },
  scrollContent: { paddingBottom: 24 },
  photoWrap: { width: '100%', height: 260 },
  photo: { width: '100%', height: '100%' },
  photoPlaceholder: {},
  headerBlock: { paddingHorizontal: 24, paddingTop: 16, gap: 6 },
  name: { fontSize: 30, lineHeight: 34 },
  scientificName: { fontStyle: 'italic', fontSize: 15 },
  firstFindTag: { fontSize: 13, fontWeight: '700', marginTop: 4 },
  section: { paddingHorizontal: 24, paddingTop: 24 },
  sectionLabel: { letterSpacing: 1, marginBottom: 10 },
  bio: { fontSize: 15, lineHeight: 22 },
  spectrogramCard: { borderRadius: 14, overflow: 'hidden', height: 110 },
  spectrogram: { width: '100%', height: '100%' },
  statsRow: { flexDirection: 'row', justifyContent: 'space-between', marginTop: 14 },
  stat: { alignItems: 'flex-start', gap: 2 },
  statLabel: { fontSize: 12 },
  confidenceRow: { flexDirection: 'row', alignItems: 'center', gap: 10, marginBottom: 8 },
  confidenceLabel: { width: 120, fontSize: 13 },
  confidenceTrack: { flex: 1, height: 8, borderRadius: 4, overflow: 'hidden' },
  confidenceFill: { height: '100%', borderRadius: 4 },
  confidenceValue: { width: 36, fontSize: 12, textAlign: 'right' },
  durationNote: { fontSize: 12, marginTop: 6 },
  buttonRow: { flexDirection: 'row', gap: 12, paddingHorizontal: 24, paddingTop: 12 },
  secondaryButton: {
    flex: 1,
    paddingVertical: 14,
    borderRadius: 14,
    borderWidth: 1,
    alignItems: 'center',
  },
  primaryButton: { flex: 1, paddingVertical: 14, borderRadius: 14, alignItems: 'center' },
  doneButton: { paddingVertical: 12, paddingHorizontal: 20 },
});
