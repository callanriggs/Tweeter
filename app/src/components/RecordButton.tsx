import { SymbolView } from 'expo-symbols';
import { Pressable, StyleSheet, View } from 'react-native';
import Animated, {
  Easing,
  useAnimatedProps,
  useSharedValue,
  withRepeat,
  withTiming,
} from 'react-native-reanimated';
import Svg, { Circle } from 'react-native-svg';
import { useEffect } from 'react';

import { useTheme } from '@/hooks/use-theme';
import type { RecordingState } from '@/hooks/use-recording';

const SIZE = 176;
const STROKE_WIDTH = 6;
const RADIUS = (SIZE - STROKE_WIDTH) / 2;
const CIRCUMFERENCE = 2 * Math.PI * RADIUS;

const AnimatedCircle = Animated.createAnimatedComponent(Circle);

interface RecordButtonProps {
  state: RecordingState;
  progress: number; // 0 (just started) -> 1 (complete)
  onPress: () => void;
}

export function RecordButton({ state, progress, onPress }: RecordButtonProps) {
  const theme = useTheme();
  const isRecording = state === 'recording' || state === 'stopping';

  const dashOffset = useSharedValue(CIRCUMFERENCE);
  useEffect(() => {
    dashOffset.value = withTiming(CIRCUMFERENCE * (1 - progress), { duration: 950, easing: Easing.linear });
  }, [progress, dashOffset]);
  const ringProps = useAnimatedProps(() => ({ strokeDashoffset: dashOffset.value }));

  const pulse = useSharedValue(1);
  useEffect(() => {
    if (isRecording) {
      pulse.value = withRepeat(withTiming(1.06, { duration: 700, easing: Easing.inOut(Easing.sin) }), -1, true);
    } else {
      pulse.value = withTiming(1, { duration: 200 });
    }
  }, [isRecording, pulse]);
  const pulseProps = useAnimatedProps(() => ({ transform: [{ scale: pulse.value }] as const }));

  return (
    <View style={styles.wrapper}>
      <Svg width={SIZE} height={SIZE} style={StyleSheet.absoluteFill}>
        <Circle
          cx={SIZE / 2}
          cy={SIZE / 2}
          r={RADIUS}
          stroke={theme.backgroundSelected}
          strokeWidth={STROKE_WIDTH}
          fill="none"
        />
        {isRecording && (
          <AnimatedCircle
            cx={SIZE / 2}
            cy={SIZE / 2}
            r={RADIUS}
            stroke={theme.accent}
            strokeWidth={STROKE_WIDTH}
            strokeLinecap="round"
            fill="none"
            strokeDasharray={CIRCUMFERENCE}
            animatedProps={ringProps}
            rotation={-90}
            origin={`${SIZE / 2}, ${SIZE / 2}`}
          />
        )}
      </Svg>

      <Animated.View style={pulseProps as never}>
        <Pressable
          onPress={onPress}
          disabled={state === 'requesting-permission' || state === 'stopping'}
          style={({ pressed }) => [
            styles.button,
            { backgroundColor: isRecording ? theme.background : theme.accent, opacity: pressed ? 0.85 : 1 },
            isRecording && { borderWidth: 2, borderColor: theme.accent },
          ]}>
          <SymbolView
            name={isRecording ? 'stop.fill' : 'mic.fill'}
            size={isRecording ? 30 : 44}
            tintColor={isRecording ? theme.accent : theme.background}
          />
        </Pressable>
      </Animated.View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    width: SIZE,
    height: SIZE,
    alignItems: 'center',
    justifyContent: 'center',
  },
  button: {
    width: SIZE - STROKE_WIDTH * 4,
    height: SIZE - STROKE_WIDTH * 4,
    borderRadius: (SIZE - STROKE_WIDTH * 4) / 2,
    alignItems: 'center',
    justifyContent: 'center',
  },
});
