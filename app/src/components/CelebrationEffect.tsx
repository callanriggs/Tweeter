import * as Haptics from 'expo-haptics';
import { useEffect, useMemo } from 'react';
import { Dimensions, StyleSheet, View } from 'react-native';
import Animated, {
  Easing,
  useAnimatedStyle,
  useSharedValue,
  withDelay,
  withSequence,
  withTiming,
} from 'react-native-reanimated';

import { RarityColors, type RarityTier } from '@/constants/theme';
import { CelebrationConfig } from '@/lib/rarity';

const { width: SCREEN_WIDTH, height: SCREEN_HEIGHT } = Dimensions.get('window');
const PIECE_COLORS_EXTRA = ['#FFFFFF', '#FFD86B'];

interface CelebrationEffectProps {
  rarity: RarityTier;
  /** Repeat finds still get a little acknowledgment, but a noticeably lighter one than a
   * first-ever discovery -- the celebration should mean something. */
  firstFind: boolean;
}

export function CelebrationEffect({ rarity, firstFind }: CelebrationEffectProps) {
  const config = CelebrationConfig[rarity];
  const pieceCount = firstFind ? config.confettiPieces : Math.round(config.confettiPieces * 0.25);
  const bursts = firstFind ? config.bursts : 1;

  useEffect(() => {
    const style = firstFind
      ? mapHaptic(config.haptic)
      : Haptics.ImpactFeedbackStyle.Light;
    if (config.haptic === 'success' && firstFind) {
      Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
    } else {
      Haptics.impactAsync(style as Haptics.ImpactFeedbackStyle);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const burstOrigins = useMemo(
    () =>
      Array.from({ length: bursts }, (_, i) => ({
        x: bursts === 1 ? SCREEN_WIDTH / 2 : (SCREEN_WIDTH * (i + 1)) / (bursts + 1),
        delay: i * 180,
      })),
    [bursts],
  );

  return (
    <View pointerEvents="none" style={StyleSheet.absoluteFill}>
      {config.glow && firstFind && <GlowOverlay color={RarityColors[rarity].glow} durationMs={config.durationMs} />}
      {burstOrigins.map((origin, burstIndex) =>
        Array.from({ length: Math.round(pieceCount / bursts) }, (_, i) => (
          <ConfettiPiece
            key={`${burstIndex}-${i}`}
            originX={origin.x}
            delay={origin.delay}
            color={pieceColor(rarity, i)}
          />
        )),
      )}
    </View>
  );
}

function mapHaptic(haptic: string): Haptics.ImpactFeedbackStyle {
  switch (haptic) {
    case 'medium':
      return Haptics.ImpactFeedbackStyle.Medium;
    case 'heavy':
      return Haptics.ImpactFeedbackStyle.Heavy;
    default:
      return Haptics.ImpactFeedbackStyle.Light;
  }
}

function pieceColor(rarity: RarityTier, index: number): string {
  const palette = [RarityColors[rarity].primary, RarityColors[rarity].glow, ...PIECE_COLORS_EXTRA];
  return palette[index % palette.length];
}

function GlowOverlay({ color, durationMs }: { color: string; durationMs: number }) {
  const opacity = useSharedValue(0);
  useEffect(() => {
    opacity.value = withSequence(
      withTiming(0.35, { duration: 300, easing: Easing.out(Easing.quad) }),
      withDelay(durationMs * 0.4, withTiming(0, { duration: durationMs * 0.5 })),
    );
  }, [opacity, durationMs]);
  const style = useAnimatedStyle(() => ({ opacity: opacity.value, backgroundColor: color }));
  return <Animated.View style={[StyleSheet.absoluteFill, style]} />;
}

function ConfettiPiece({ originX, delay, color }: { originX: number; delay: number; color: string }) {
  const translateX = useSharedValue(0);
  const translateY = useSharedValue(0);
  const rotate = useSharedValue(0);
  const opacity = useSharedValue(1);

  useEffect(() => {
    const angle = (Math.random() - 0.5) * 2; // -1..1, spread direction
    const burstDistanceX = angle * (60 + Math.random() * 90);
    const burstUpY = -(80 + Math.random() * 100);
    const fallY = SCREEN_HEIGHT * (0.55 + Math.random() * 0.35);
    const driftX = burstDistanceX + (Math.random() - 0.5) * 60;
    const spin = (Math.random() > 0.5 ? 1 : -1) * (360 * (2 + Math.random() * 3));
    const burstDuration = 380 + Math.random() * 120;
    const fallDuration = 1100 + Math.random() * 700;

    translateX.value = withDelay(
      delay,
      withSequence(
        withTiming(burstDistanceX, { duration: burstDuration, easing: Easing.out(Easing.quad) }),
        withTiming(driftX, { duration: fallDuration, easing: Easing.inOut(Easing.quad) }),
      ),
    );
    translateY.value = withDelay(
      delay,
      withSequence(
        withTiming(burstUpY, { duration: burstDuration, easing: Easing.out(Easing.quad) }),
        withTiming(fallY, { duration: fallDuration, easing: Easing.in(Easing.quad) }),
      ),
    );
    rotate.value = withDelay(delay, withTiming(spin, { duration: burstDuration + fallDuration, easing: Easing.linear }));
    opacity.value = withDelay(
      delay + burstDuration + fallDuration * 0.6,
      withTiming(0, { duration: fallDuration * 0.4 }),
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const style = useAnimatedStyle(() => ({
    transform: [
      { translateX: translateX.value },
      { translateY: translateY.value },
      { rotate: `${rotate.value}deg` },
    ],
    opacity: opacity.value,
  }));

  const isRound = Math.random() > 0.5;

  return (
    <Animated.View
      style={[
        styles.piece,
        style,
        {
          left: originX - 4,
          top: SCREEN_HEIGHT * 0.32,
          backgroundColor: color,
          borderRadius: isRound ? 4 : 1,
        },
      ]}
    />
  );
}

const styles = StyleSheet.create({
  piece: {
    position: 'absolute',
    width: 8,
    height: 8,
  },
});
