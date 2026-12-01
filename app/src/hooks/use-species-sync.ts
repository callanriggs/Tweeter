import { useSQLiteContext } from 'expo-sqlite';
import { useEffect, useState } from 'react';

import { fetchSpeciesMetadata } from '@/lib/api';
import { getBackendUrl, replaceSpeciesMetadata, type SpeciesMetadata } from '@/lib/db';

/** Fetches the current species list from the backend once on mount and caches it into
 * SQLite, so the Gallery can render fully offline afterward. Failure is non-fatal --
 * whatever's already cached from a previous sync just keeps being used. */
export function useSpeciesSync() {
  const db = useSQLiteContext();
  const [status, setStatus] = useState<'syncing' | 'done' | 'offline'>('syncing');

  useEffect(() => {
    let cancelled = false;

    (async () => {
      try {
        const backendUrl = await getBackendUrl(db);
        const response = await fetchSpeciesMetadata(backendUrl);
        const species: SpeciesMetadata[] = Object.entries(response.species).map(([name, meta]) => ({
          name,
          ...meta,
        }));
        if (!cancelled) {
          await replaceSpeciesMetadata(db, species);
          setStatus('done');
        }
      } catch {
        if (!cancelled) setStatus('offline');
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [db]);

  return status;
}
