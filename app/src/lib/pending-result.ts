import type { PredictResponse } from '@/lib/api';

/** Hands off a freshly-completed prediction from the Record screen to the Result modal.
 * A plain module singleton is enough here -- it's a single in-process handoff (record,
 * then immediately navigate), not state that needs to survive a reload or be shared
 * reactively across many screens, so a full Context provider would be overkill. */
export interface PendingResult {
  response: PredictResponse;
  permanentAudioUri: string;
}

let pending: PendingResult | null = null;

export function setPendingResult(result: PendingResult) {
  pending = result;
}

export function takePendingResult(): PendingResult | null {
  const result = pending;
  pending = null;
  return result;
}
