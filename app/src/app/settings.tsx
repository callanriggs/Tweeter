import { useSQLiteContext } from 'expo-sqlite';
import { useEffect, useState } from 'react';
import { Pressable, StyleSheet, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { ThemedText } from '@/components/themed-text';
import { useTheme } from '@/hooks/use-theme';
import { checkHealth, fetchSpeciesMetadata } from '@/lib/api';
import { DEFAULT_BACKEND_URL, getBackendUrl, replaceSpeciesMetadata, setBackendUrl, type SpeciesMetadata } from '@/lib/db';

type ConnectionState = 'unknown' | 'checking' | 'connected' | 'unreachable';

export default function SettingsScreen() {
  const theme = useTheme();
  const db = useSQLiteContext();
  const [url, setUrl] = useState(DEFAULT_BACKEND_URL);
  const [savedUrl, setSavedUrl] = useState(DEFAULT_BACKEND_URL);
  const [connection, setConnection] = useState<ConnectionState>('unknown');
  const [syncMessage, setSyncMessage] = useState<string | null>(null);
  const [syncing, setSyncing] = useState(false);

  useEffect(() => {
    getBackendUrl(db).then((stored) => {
      setUrl(stored);
      setSavedUrl(stored);
    });
  }, [db]);

  const handleSave = async () => {
    const trimmed = url.trim().replace(/\/$/, '');
    await setBackendUrl(db, trimmed);
    setUrl(trimmed);
    setSavedUrl(trimmed);
    setConnection('unknown');
  };

  const handleTestConnection = async () => {
    setConnection('checking');
    const ok = await checkHealth(url.trim().replace(/\/$/, ''));
    setConnection(ok ? 'connected' : 'unreachable');
  };

  const handleRefreshSpecies = async () => {
    setSyncing(true);
    setSyncMessage(null);
    try {
      const response = await fetchSpeciesMetadata(savedUrl);
      const species: SpeciesMetadata[] = Object.entries(response.species).map(([name, meta]) => ({
        name,
        ...meta,
      }));
      await replaceSpeciesMetadata(db, species);
      setSyncMessage(`Synced ${species.length} species.`);
    } catch (e) {
      setSyncMessage(e instanceof Error ? e.message : 'Sync failed.');
    } finally {
      setSyncing(false);
    }
  };

  return (
    <SafeAreaView style={[styles.container, { backgroundColor: theme.background }]} edges={['bottom']}>
      <View style={styles.section}>
        <ThemedText type="smallBold" themeColor="textSecondary" style={styles.sectionLabel}>
          BACKEND SERVER
        </ThemedText>
        <ThemedText themeColor="textSecondary" style={styles.hint}>
          The local server's address. This machine's LAN IP can change (e.g. after a
          router reboot) — update it here if the app stops connecting.
        </ThemedText>
        <TextInput
          value={url}
          onChangeText={setUrl}
          placeholder="http://192.168.1.39:8000"
          placeholderTextColor={theme.textSecondary}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
          style={[styles.input, { backgroundColor: theme.backgroundElement, color: theme.text }]}
        />

        <View style={styles.buttonRow}>
          <Pressable
            style={[styles.button, { backgroundColor: theme.backgroundElement }]}
            onPress={handleTestConnection}>
            <ThemedText type="smallBold">Test Connection</ThemedText>
          </Pressable>
          <Pressable style={[styles.button, { backgroundColor: theme.accent }]} onPress={handleSave}>
            <ThemedText type="smallBold" themeColor="background">
              Save
            </ThemedText>
          </Pressable>
        </View>

        {connection !== 'unknown' && (
          <ThemedText
            themeColor={connection === 'connected' ? 'accent' : 'textSecondary'}
            style={styles.statusText}>
            {connection === 'checking' && 'Checking...'}
            {connection === 'connected' && '✓ Connected'}
            {connection === 'unreachable' && '✗ Could not reach server'}
          </ThemedText>
        )}
      </View>

      <View style={styles.section}>
        <ThemedText type="smallBold" themeColor="textSecondary" style={styles.sectionLabel}>
          SPECIES LIST
        </ThemedText>
        <ThemedText themeColor="textSecondary" style={styles.hint}>
          Normally synced automatically on launch. Use this after the backend has been
          redeployed with new species, without waiting for a restart.
        </ThemedText>
        <Pressable
          style={[styles.button, styles.fullWidthButton, { backgroundColor: theme.backgroundElement }]}
          onPress={handleRefreshSpecies}
          disabled={syncing}>
          <ThemedText type="smallBold">{syncing ? 'Syncing...' : 'Refresh Species List'}</ThemedText>
        </Pressable>
        {syncMessage && (
          <ThemedText themeColor="textSecondary" style={styles.statusText}>
            {syncMessage}
          </ThemedText>
        )}
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  section: { paddingHorizontal: 24, paddingTop: 28 },
  sectionLabel: { letterSpacing: 1, marginBottom: 8 },
  hint: { fontSize: 13, lineHeight: 18, marginBottom: 14 },
  input: {
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 15,
  },
  buttonRow: { flexDirection: 'row', gap: 10, marginTop: 12 },
  button: { flex: 1, paddingVertical: 12, borderRadius: 12, alignItems: 'center' },
  fullWidthButton: { flex: undefined },
  statusText: { fontSize: 13, marginTop: 10 },
});
