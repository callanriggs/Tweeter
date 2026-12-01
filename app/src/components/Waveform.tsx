import { useEffect } from 'react';
import { StyleSheet, View } from 'react-native';
import Animated, {
  Easing,
  useAnimatedStyle,
  useSharedValue,
  withRepeat,
  withTiming,
} from 'react-native-reanimated';

import { useTheme } from '@/hooks/use-theme';

const BAR_COUNT = 28;
const BAR_WIDTH = 4;
const BAR_GAP = 3;
const MIN_HEIGHT = 4;
const MAX_HEIGHT = 64;

interface WaveformProps {
  /** Recent normalized levels (0-1), oldest first, newest last. Pass null/empty while
   * metering data isn't available yet -- the bars fall back to a gentle idle pulse so the
   * UI never looks frozen or broken (expo-audio's live metering has known reliability
   * quirks on some devices/SDK combinations). */
  levels: number[] | null;
  active: boolean;
}

export function Waveform({ levels, active }: WaveformProps) {
  const bars = Array.from({ length: BAR_COUNT }, (_, i) => {
    const level = levels && levels.length > 0 ? levels[levels.length - BAR_COUNT + i] : undefined;
    return level ?? 0;
  });
  const hasRealLevels = !!levels && levels.length > 0;

  return (
    <View style={styles.row}>
      {bars.map((level, i) => (
        <WaveformBar key={i} level={level} active={active} usePulseFallback={active && !hasRealLevels} index={i} />
      ))}
    </View>
  );
}

function WaveformBar({
  level,
  active,
  usePulseFallback,
  index,
}: {
  level: number;
  active: boolean;
  usePulseFallback: boolean;
  index: number;
}) {
  const theme = useTheme();
  const height = useSharedValue(MIN_HEIGHT);

  useEffect(() => {
    if (usePulseFallback) {
      height.value = withRepeat(
        withTiming(MAX_HEIGHT * (0.3 + 0.4 * Math.sin(index)), {
          duration: 500 + (index % 5) * 80,
          easing: Easing.inOut(Easing.sin),
        }),
        -1,
        true,
      );
    } else if (active) {
      const target = MIN_HEIGHT + level * (MAX_HEIGHT - MIN_HEIGHT);
      height.value = withTiming(target, { duration: 120, easing: Easing.out(Easing.quad) });
    } else {
      height.value = withTiming(MIN_HEIGHT, { duration: 200 });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [level, active, usePulseFallback]);

  const animatedStyle = useAnimatedStyle(() => ({ height: height.value }));

  return (
    <Animated.View
      style={[
        styles.bar,
        animatedStyle,
        { backgroundColor: active ? theme.accent : theme.textSecondary },
      ]}
    />
  );
}

const styles = StyleSheet.create({
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    height: MAX_HEIGHT,
    gap: BAR_GAP,
  },
  bar: {
    width: BAR_WIDTH,
    borderRadius: BAR_WIDTH / 2,
  },
});
