import { Image } from 'expo-image';
import { SymbolView } from 'expo-symbols';
import { Pressable, StyleSheet, View } from 'react-native';

import { RarityColors } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';
import type { GallerySpecies } from '@/lib/db';
import { ThemedText } from '@/components/themed-text';

interface SpeciesCardProps {
  species: GallerySpecies;
  onPress: () => void;
}

export function SpeciesCard({ species, onPress }: SpeciesCardProps) {
  const theme = useTheme();
  const rarityColor = RarityColors[species.rarity].primary;

  if (!species.found) {
    return (
      <View style={styles.wrap}>
        <View style={[styles.imageBox, styles.locked, { backgroundColor: theme.backgroundElement }]}>
          <SymbolView name="questionmark" size={26} tintColor={theme.textSecondary} />
        </View>
        <ThemedText themeColor="textSecondary" style={styles.name} numberOfLines={1}>
          ???
        </ThemedText>
      </View>
    );
  }

  return (
    <Pressable style={styles.wrap} onPress={onPress}>
      <View style={[styles.imageBox, { borderColor: rarityColor }]}>
        <Image
          source={{ uri: species.image_url }}
          style={styles.image}
          contentFit="cover"
          contentPosition="top"
          transition={150}
        />
        {species.sightingCount > 1 && (
          <View style={[styles.countBadge, { backgroundColor: rarityColor }]}>
            <ThemedText style={styles.countText} themeColor="background">
              {species.sightingCount}
            </ThemedText>
          </View>
        )}
      </View>
      <ThemedText style={styles.name} numberOfLines={1}>
        {species.name}
      </ThemedText>
    </Pressable>
  );
}

const CARD_SIZE = 96;

const styles = StyleSheet.create({
  wrap: { width: CARD_SIZE, alignItems: 'center', gap: 6 },
  imageBox: {
    width: CARD_SIZE,
    height: CARD_SIZE,
    borderRadius: 16,
    overflow: 'hidden',
    borderWidth: 2,
  },
  locked: { alignItems: 'center', justifyContent: 'center', borderWidth: 0 },
  image: { width: '100%', height: '100%' },
  countBadge: {
    position: 'absolute',
    right: 4,
    bottom: 4,
    minWidth: 18,
    height: 18,
    borderRadius: 9,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 4,
  },
  countText: { fontSize: 11, fontWeight: '700' },
  name: { fontSize: 12, textAlign: 'center', width: CARD_SIZE },
});
