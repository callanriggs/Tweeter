import { useCallback, useEffect, useRef, useState } from 'react';
import {
  requestRecordingPermissionsAsync,
  RecordingPresets,
  setAudioModeAsync,
  useAudioRecorder,
  useAudioRecorderState,
} from 'expo-audio';

const RECORD_SECONDS = 10;
const LEVEL_HISTORY = 40;
const METERING_POLL_MS = 120;
// Rough voice/ambient-sound dB range for normalizing metering to 0-1; true silence floor
// (-160dB) is rarely useful for a level meter, most real signal lives in -60..0.
const DB_FLOOR = -60;

export type RecordingState = 'idle' | 'requesting-permission' | 'recording' | 'stopping';

function normalizeDb(db: number): number {
  return Math.max(0, Math.min(1, (db - DB_FLOOR) / -DB_FLOOR));
}

export function useRecording(onComplete: (uri: string) => void) {
  const [state, setState] = useState<RecordingState>('idle');
  const [secondsRemaining, setSecondsRemaining] = useState(RECORD_SECONDS);
  const [levels, setLevels] = useState<number[]>([]);
  const [error, setError] = useState<string | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const cancelledRef = useRef(false);

  const recorder = useAudioRecorder({ ...RecordingPresets.HIGH_QUALITY, isMeteringEnabled: true });
  const recorderState = useAudioRecorderState(recorder, METERING_POLL_MS);

  useEffect(() => {
    if (state === 'recording' && typeof recorderState.metering === 'number') {
      setLevels((prev) => [...prev.slice(-(LEVEL_HISTORY - 1)), normalizeDb(recorderState.metering!)]);
    }
  }, [recorderState.metering, state]);

  const clearTimer = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const stopAndFinish = useCallback(async () => {
    clearTimer();
    setState('stopping');
    try {
      await recorder.stop();
    } catch (e) {
      if (!cancelledRef.current) setError(e instanceof Error ? e.message : 'Recording failed');
      setState('idle');
      return;
    }
    if (cancelledRef.current) {
      setState('idle');
      return;
    }
    const uri = recorder.uri;
    setState('idle');
    if (uri) onComplete(uri);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recorder, onComplete]);

  const start = useCallback(async () => {
    setError(null);
    setLevels([]);
    cancelledRef.current = false;
    setState('requesting-permission');

    const permission = await requestRecordingPermissionsAsync();
    if (!permission.granted) {
      setError('Microphone access is needed to identify bird calls.');
      setState('idle');
      return;
    }

    try {
      // Requesting permission isn't enough on its own -- iOS also requires the audio
      // session to be explicitly put into a recording-capable mode, or prepareToRecordAsync
      // throws RecordingDisabledException.
      await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true });
      await recorder.prepareToRecordAsync();
      recorder.record();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not start recording');
      setState('idle');
      return;
    }

    setState('recording');
    setSecondsRemaining(RECORD_SECONDS);
    timerRef.current = setInterval(() => {
      setSecondsRemaining((prev) => {
        if (prev <= 1) {
          stopAndFinish();
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recorder]);

  /** Aborts without submitting for prediction -- lets the user back out of an accidental tap. */
  const cancel = useCallback(() => {
    cancelledRef.current = true;
    clearTimer();
    recorder.stop().catch(() => {});
    setState('idle');
  }, [recorder]);

  useEffect(() => () => clearTimer(), []);

  return { state, secondsRemaining, totalSeconds: RECORD_SECONDS, levels, error, start, cancel };
}
