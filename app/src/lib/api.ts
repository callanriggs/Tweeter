import type { SpeciesMetadata } from '@/lib/db';

export interface PredictionAlternative {
  species: string;
  confidence: number;
}

export interface CallAnalysis {
  analyzed_window_start_sec: number;
  duration_sec: number;
  dominant_frequency_hz: number;
  pattern: string;
  spectrogram_png_base64: string;
}

export interface WindowPrediction {
  start_sec: number;
  predictions: PredictionAlternative[];
}

export interface PredictResponse {
  model_version: string;
  duration_sec: number;
  num_windows: number;
  /** False when the recording doesn't confidently match any known species -- e.g. human
   * speech, silence, or background noise. The model always outputs *some* species (a
   * closed-set classifier can't say "none of these"), so this flag is a separate
   * out-of-distribution check layered on top; treat top_prediction as unreliable when
   * this is false rather than trusting the raw confidence number. */
  confident: boolean;
  rejection_reasons: string[];
  top_prediction: PredictionAlternative;
  alternatives: PredictionAlternative[];
  call_analysis: CallAnalysis;
  windows: WindowPrediction[];
}

export interface SpeciesMetadataResponse {
  model_version: string;
  species_count: number;
  species: Record<string, Omit<SpeciesMetadata, 'name'>>;
}

class ApiError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
    this.name = 'ApiError';
  }
}

async function checkedFetch(url: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new ApiError(
      `Couldn't reach the server at ${url}. Check that it's running and your phone is on the same WiFi network (see Settings).`,
    );
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail ?? detail;
    } catch {
      // ignore, use statusText
    }
    throw new ApiError(detail, response.status);
  }
  return response;
}

export async function checkHealth(backendUrl: string): Promise<boolean> {
  try {
    const res = await fetch(`${backendUrl}/health`, { signal: AbortSignal.timeout(5000) });
    return res.ok;
  } catch {
    return false;
  }
}

export async function fetchSpeciesMetadata(backendUrl: string): Promise<SpeciesMetadataResponse> {
  const res = await checkedFetch(`${backendUrl}/species/metadata`);
  return res.json();
}

export async function predictBirdCall(backendUrl: string, audioUri: string): Promise<PredictResponse> {
  const filename = audioUri.split('/').pop() ?? 'recording.m4a';
  const extension = filename.split('.').pop()?.toLowerCase() ?? 'm4a';
  const mimeByExt: Record<string, string> = { m4a: 'audio/m4a', mp4: 'audio/mp4', wav: 'audio/wav', caf: 'audio/x-caf' };

  const formData = new FormData();
  // React Native's fetch/FormData accepts this shape for file uploads (not a real Blob).
  formData.append('file', {
    uri: audioUri,
    name: filename,
    type: mimeByExt[extension] ?? 'audio/m4a',
  } as unknown as Blob);

  const res = await checkedFetch(`${backendUrl}/predict`, {
    method: 'POST',
    body: formData,
    headers: { Accept: 'application/json' },
  });
  return res.json();
}
