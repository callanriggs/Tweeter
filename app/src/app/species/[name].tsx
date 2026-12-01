import { Image } from 'expo-image';
import { useAudioPlayer, useAudioPlayerStatus } from 'expo-audio';
import { useLocalSearchParams, useRouter } from 'expo-router';
import { SymbolView } from 'expo-symbols';
import { useSQLiteContext } from 'expo-sqlite';
import { useEffect, useState } from 'react';
import { Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';

import { RarityBadge } from '@/components/RarityBadge';
import { ThemedText } from '@/components/themed-text';
import { useTheme } from '@/hooks/use-theme';
import { getSightingsForSpecies, getSpeciesMetadata, type SightingRow, type SpeciesMetadata } from '@/lib/db';

export default function SpeciesDetailScreen() {
  const { name } = useLocalSearchParams<{ name: string }>();
  const theme = useTheme();
  const router = useRouter();
  const insets = useSafeAreaInsets();
  const db = useSQLiteContext();
  const [species, setSpecies] = useState<SpeciesMetadata | null>(null);
  const [sightings, setSightings] = useState<SightingRow[]>([]);

  useEffect(() => {
    if (!name) return;
    getSpeciesMetadata(db, name).then(setSpecies);
    getSightingsForSpecies(db, name).then(setSightings);
  }, [db, name]);

  const closeButton = (
    <Pressable
      onPress={() => (router.canGoBack() ? router.back() : router.replace('/gallery'))}
      hitSlop={12}
      style={[styles.closeButton, { top: insets.top + 8, backgroundColor: 'rgba(0,0,0,0.4)' }]}>
      <SymbolView name="xmark" size={16} tintColor="#fff" />
    </Pressable>
  );

  if (!species) {
    return (
      <SafeAreaView style={[styles.container, { backgroundColor: theme.background }]}>
        {closeButton}
      </SafeAreaView>
    );
  }

  return (
    <SafeAreaView style={[styles.container, { backgroundColor: theme.background }]} edges={['bottom']}>
      {closeButton}
      <ScrollView contentContainerStyle={styles.scrollContent}>
        <Image
          source={{ uri: species.image_url }}
          style={styles.photo}
          contentFit="cover"
          contentPosition="top"
        />

        <View style={styles.headerBlock}>
          <RarityBadge rarity={species.rarity} size="large" />
          <ThemedText type="title" style={styles.name}>
            {species.name}
          </ThemedText>
          <ThemedText themeColor="textSecondary" style={styles.scientificName}>
            {species.scientific_name}
          </ThemedText>
        </View>

        <View style={styles.section}>
          <ThemedText type="smallBold" themeColor="textSecondary" style={styles.sectionLabel}>
            ABOUT
          </ThemedText>
          <ThemedText style={styles.bio}>{species.bio}</ThemedText>
        </View>

        <View style={styles.section}>
          <ThemedText type="smallBold" themeColor="textSecondary" style={styles.sectionLabel}>
            YOUR RECORDINGS ({sightings.length})
          </ThemedText>
          {sightings.map((sighting) => (
            <SightingRowItem key={sighting.id} sighting={sighting} />
          ))}
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

function SightingRowItem({ sighting }: { sighting: SightingRow }) {
  const theme = useTheme();
  const player = useAudioPlayer(sighting.audio_path ?? undefined);
  const status = useAudioPlayerStatus(player);

  const date = new Date(sighting.recorded_at);
  const dateLabel = date.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });

  return (
    <View style={[styles.sightingRow, { backgroundColor: theme.backgroundElement }]}>
      <Pressable
        onPress={() => (status.playing ? player.pause() : player.play())}
        disabled={!sighting.audio_path}
        style={[styles.playButton, { backgroundColor: theme.accent }]}>
        <SymbolView name={status.playing ? 'pause.fill' : 'play.fill'} size={16} tintColor={theme.background} />
      </Pressable>
      <View style={styles.sightingInfo}>
        <ThemedText type="smallBold">{dateLabel}</ThemedText>
        <ThemedText themeColor="textSecondary" style={styles.sightingMeta}>
          {Math.round(sighting.confidence * 100)}% confidence
          {sighting.pattern ? ` · ${sighting.pattern}` : ''}
        </ThemedText>
      </View>
      {sighting.spectrogram_path && (
        <Image source={{ uri: sighting.spectrogram_path }} style={styles.miniSpectrogram} contentFit="cover" />
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  closeButton: {
    position: 'absolute',
    left: 16,
    zIndex: 10,
    width: 32,
    height: 32,
    borderRadius: 16,
    alignItems: 'center',
    justifyContent: 'center',
  },
  scrollContent: { paddingBottom: 40 },
  photo: { width: '100%', height: 280 },
  headerBlock: { paddingHorizontal: 24, paddingTop: 16, gap: 6 },
  name: { fontSize: 30, lineHeight: 34 },
  scientificName: { fontStyle: 'italic', fontSize: 15 },
  section: { paddingHorizontal: 24, paddingTop: 24 },
  sectionLabel: { letterSpacing: 1, marginBottom: 10 },
  bio: { fontSize: 15, lineHeight: 22 },
  sightingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    padding: 10,
    borderRadius: 14,
    marginBottom: 10,
  },
  playButton: {
    width: 36,
    height: 36,
    borderRadius: 18,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sightingInfo: { flex: 1, gap: 2 },
  sightingMeta: { fontSize: 12 },
  miniSpectrogram: { width: 56, height: 36, borderRadius: 8 },
});
