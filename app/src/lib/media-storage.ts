import { Directory, File, Paths } from 'expo-file-system';

const recordingsDir = new Directory(Paths.document, 'recordings');
const spectrogramsDir = new Directory(Paths.document, 'spectrograms');

const BASE64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

/** The installed expo-file-system's native iOS binding for File.write() only accepts a
 * single argument -- passing a second {encoding} options object (as its own TS types
 * declare should work) throws InvalidArgsNumberException at runtime. Decoding base64 to
 * raw bytes ourselves and writing a plain Uint8Array sidesteps that broken overload. */
function base64ToBytes(base64: string): Uint8Array {
  const clean = base64.replace(/=+$/, '');
  const bytes: number[] = [];
  let buffer = 0;
  let bits = 0;
  for (const char of clean) {
    const value = BASE64_CHARS.indexOf(char);
    if (value === -1) continue;
    buffer = (buffer << 6) | value;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      bytes.push((buffer >> bits) & 0xff);
    }
  }
  return new Uint8Array(bytes);
}

function ensureDir(dir: Directory) {
  if (!dir.exists) {
    dir.create({ intermediates: true });
  }
}

/** Copies a just-recorded clip (expo-audio writes to a cache/temp location) into permanent
 * app storage so it survives after the temp file is cleaned up, and can be replayed later
 * from the Gallery. Returns the new permanent file's URI. */
export async function saveRecordingPermanently(tempUri: string): Promise<string> {
  ensureDir(recordingsDir);
  const source = new File(tempUri);
  const extension = source.extension || '.m4a';
  const dest = new File(recordingsDir, `${Date.now()}${extension}`);
  await source.copy(dest);
  return dest.uri;
}

/** Decodes the base64 spectrogram PNG returned by /predict and saves it as a real file, so
 * the Gallery/Detail screens can just reference a URI instead of holding base64 blobs around. */
export function saveSpectrogram(base64Png: string): string {
  ensureDir(spectrogramsDir);
  const dest = new File(spectrogramsDir, `${Date.now()}.png`);
  dest.create();
  dest.write(base64ToBytes(base64Png));
  return dest.uri;
}
