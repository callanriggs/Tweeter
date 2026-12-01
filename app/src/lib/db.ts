import type { SQLiteDatabase } from 'expo-sqlite';

import type { RarityTier } from '@/constants/theme';

export const DATABASE_NAME = 'sf_birds.db';
export const DEFAULT_BACKEND_URL = 'http://192.168.1.39:8000';
const BACKEND_URL_KEY = 'backend_url';

export interface SpeciesMetadata {
  name: string;
  scientific_name: string;
  bio: string;
  image_url: string;
  image_attribution: string;
  rarity: RarityTier;
}

export interface SightingRow {
  id: number;
  species_name: string;
  confidence: number;
  recorded_at: string; // ISO timestamp
  audio_path: string | null;
  dominant_frequency_hz: number | null;
  pattern: string | null;
  spectrogram_path: string | null;
}

export interface GallerySpecies extends SpeciesMetadata {
  found: boolean;
  sightingCount: number;
  firstFoundAt: string | null;
}

/** Runs once via SQLiteProvider's onInit -- creates tables if they don't exist yet. */
export async function initDatabase(db: SQLiteDatabase) {
  await db.execAsync(`
    PRAGMA journal_mode = WAL;

    CREATE TABLE IF NOT EXISTS species (
      name TEXT PRIMARY KEY,
      scientific_name TEXT NOT NULL,
      bio TEXT NOT NULL,
      image_url TEXT NOT NULL,
      image_attribution TEXT NOT NULL,
      rarity TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS sightings (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      species_name TEXT NOT NULL,
      confidence REAL NOT NULL,
      recorded_at TEXT NOT NULL,
      audio_path TEXT,
      dominant_frequency_hz REAL,
      pattern TEXT,
      spectrogram_path TEXT,
      FOREIGN KEY (species_name) REFERENCES species(name)
    );

    CREATE TABLE IF NOT EXISTS settings (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );
  `);
}

export async function replaceSpeciesMetadata(db: SQLiteDatabase, species: SpeciesMetadata[]) {
  await db.withTransactionAsync(async () => {
    for (const sp of species) {
      await db.runAsync(
        `INSERT INTO species (name, scientific_name, bio, image_url, image_attribution, rarity)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT(name) DO UPDATE SET
           scientific_name=excluded.scientific_name, bio=excluded.bio,
           image_url=excluded.image_url, image_attribution=excluded.image_attribution,
           rarity=excluded.rarity`,
        sp.name, sp.scientific_name, sp.bio, sp.image_url, sp.image_attribution, sp.rarity,
      );
    }
  });
}

export async function getGallerySpecies(db: SQLiteDatabase): Promise<GallerySpecies[]> {
  return db.getAllAsync<GallerySpecies>(`
    SELECT
      s.name, s.scientific_name, s.bio, s.image_url, s.image_attribution, s.rarity,
      COUNT(sg.id) > 0 AS found,
      COUNT(sg.id) AS sightingCount,
      MIN(sg.recorded_at) AS firstFoundAt
    FROM species s
    LEFT JOIN sightings sg ON sg.species_name = s.name
    GROUP BY s.name
    ORDER BY s.name
  `);
}

export async function getSpeciesMetadata(db: SQLiteDatabase, name: string): Promise<SpeciesMetadata | null> {
  return db.getFirstAsync<SpeciesMetadata>('SELECT * FROM species WHERE name = ?', name);
}

export async function hasBeenFoundBefore(db: SQLiteDatabase, speciesName: string): Promise<boolean> {
  const row = await db.getFirstAsync<{ c: number }>(
    'SELECT COUNT(*) as c FROM sightings WHERE species_name = ?',
    speciesName,
  );
  return (row?.c ?? 0) > 0;
}

export interface NewSighting {
  speciesName: string;
  confidence: number;
  audioPath: string | null;
  dominantFrequencyHz: number | null;
  pattern: string | null;
  spectrogramPath: string | null;
}

export async function addSighting(db: SQLiteDatabase, sighting: NewSighting): Promise<number> {
  const result = await db.runAsync(
    `INSERT INTO sightings (species_name, confidence, recorded_at, audio_path, dominant_frequency_hz, pattern, spectrogram_path)
     VALUES (?, ?, ?, ?, ?, ?, ?)`,
    sighting.speciesName,
    sighting.confidence,
    new Date().toISOString(),
    sighting.audioPath,
    sighting.dominantFrequencyHz,
    sighting.pattern,
    sighting.spectrogramPath,
  );
  return result.lastInsertRowId;
}

export async function getSightingsForSpecies(db: SQLiteDatabase, speciesName: string): Promise<SightingRow[]> {
  return db.getAllAsync<SightingRow>(
    'SELECT * FROM sightings WHERE species_name = ? ORDER BY recorded_at DESC',
    speciesName,
  );
}

export async function getBackendUrl(db: SQLiteDatabase): Promise<string> {
  const row = await db.getFirstAsync<{ value: string }>('SELECT value FROM settings WHERE key = ?', BACKEND_URL_KEY);
  return row?.value ?? DEFAULT_BACKEND_URL;
}

export async function setBackendUrl(db: SQLiteDatabase, url: string) {
  await db.runAsync(
    `INSERT INTO settings (key, value) VALUES (?, ?)
     ON CONFLICT(key) DO UPDATE SET value=excluded.value`,
    BACKEND_URL_KEY, url,
  );
}
