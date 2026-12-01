import { useRouter, useFocusEffect } from 'expo-router';
import { SymbolView } from 'expo-symbols';
import { useSQLiteContext } from 'expo-sqlite';
import { useCallback, useState } from 'react';
import { Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { SpeciesCard } from '@/components/SpeciesCard';
import { ThemedText } from '@/components/themed-text';
import { RarityColors, RarityTiers } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';
import { getGallerySpecies, type GallerySpecies } from '@/lib/db';

export default function GalleryScreen() {
  const theme = useTheme();
  const router = useRouter();
  const db = useSQLiteContext();
  const [species, setSpecies] = useState<GallerySpecies[]>([]);

  useFocusEffect(
    useCallback(() => {
      getGallerySpecies(db).then(setSpecies);
    }, [db]),
  );

  const foundCount = species.filter((s) => s.found).length;
  const byTier = RarityTiers.map((tier) => ({
    tier,
    items: species.filter((s) => s.rarity === tier),
  })).filter((g) => g.items.length > 0);

  return (
    <SafeAreaView style={[styles.container, { backgroundColor: theme.background }]} edges={['top', 'bottom']}>
      <View style={styles.header}>
        <View>
          <ThemedText type="title" style={styles.title}>
            Gallery
          </ThemedText>
          <ThemedText themeColor="textSecondary">
            {foundCount} / {species.length} species found
          </ThemedText>
        </View>
        <Pressable
          onPress={() => router.push('/settings')}
          hitSlop={12}
          style={[styles.settingsButton, { backgroundColor: theme.backgroundElement }]}>
          <SymbolView name="gearshape.fill" size={18} tintColor={theme.textSecondary} />
        </Pressable>
      </View>

      <ScrollView contentContainerStyle={styles.scrollContent}>
        {byTier.map(({ tier, items }) => (
          <View key={tier} style={styles.section}>
            <View style={styles.sectionHeader}>
              <View style={[styles.tierDot, { backgroundColor: RarityColors[tier].primary }]} />
              <ThemedText type="smallBold" style={styles.sectionTitle}>
                {tier.toUpperCase()}
              </ThemedText>
              <ThemedText themeColor="textSecondary" style={styles.sectionCount}>
                {items.filter((i) => i.found).length}/{items.length}
              </ThemedText>
            </View>
            <View style={styles.grid}>
              {items.map((sp) => (
                <SpeciesCard
                  key={sp.name}
                  species={sp}
                  onPress={() => router.push({ pathname: '/species/[name]', params: { name: sp.name } })}
                />
              ))}
            </View>
          </View>
        ))}
        {species.length === 0 && (
          <View style={styles.empty}>
            <ThemedText themeColor="textSecondary">Syncing species list...</ThemedText>
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    paddingHorizontal: 24,
    paddingTop: 12,
  },
  title: { fontSize: 34, lineHeight: 38 },
  settingsButton: {
    width: 36,
    height: 36,
    borderRadius: 18,
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 4,
  },
  scrollContent: { paddingHorizontal: 24, paddingTop: 20, paddingBottom: 40 },
  section: { marginBottom: 28 },
  sectionHeader: { flexDirection: 'row', alignItems: 'center', gap: 8, marginBottom: 14 },
  tierDot: { width: 8, height: 8, borderRadius: 4 },
  sectionTitle: { letterSpacing: 1 },
  sectionCount: { fontSize: 12, marginLeft: 'auto' },
  grid: { flexDirection: 'row', flexWrap: 'wrap', gap: 14 },
  empty: { paddingTop: 60, alignItems: 'center' },
});
