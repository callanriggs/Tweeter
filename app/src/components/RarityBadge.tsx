import { StyleSheet, Text, View } from 'react-native';

import { RarityColors, type RarityTier } from '@/constants/theme';

interface RarityBadgeProps {
  rarity: RarityTier;
  size?: 'small' | 'large';
}

export function RarityBadge({ rarity, size = 'small' }: RarityBadgeProps) {
  const color = RarityColors[rarity].primary;
  const large = size === 'large';
  return (
    <View
      style={[
        styles.badge,
        large && styles.badgeLarge,
        { backgroundColor: `${color}26`, borderColor: color },
      ]}>
      <View style={[styles.dot, { backgroundColor: color }]} />
      <Text style={{ color, fontWeight: '700', fontSize: large ? 15 : 12, letterSpacing: 0.5 }}>
        {rarity.toUpperCase()}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  badge: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    gap: 6,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 999,
    borderWidth: 1,
  },
  badgeLarge: {
    paddingHorizontal: 14,
    paddingVertical: 7,
  },
  dot: {
    width: 7,
    height: 7,
    borderRadius: 4,
  },
});
