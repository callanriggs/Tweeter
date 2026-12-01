# SF Bird Call Classifier — iOS App

Shazam-style bird call ID: tap to listen, get a species match with photo/bio/call
analysis, and build a rarity-tiered collection in the Gallery.

## Running it

**1. Start the backend first** (from the project root, not this `app/` folder):
```
cd C:\Users\calri\Tweeter
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```
See `../server/README.md` for details (redeploying after retraining, troubleshooting).

**2. Start the Expo dev server** (from this `app/` folder):
```
npx expo start
```
This prints a QR code.

**3. Open it on your iPhone**: install **Expo Go** from the App Store, then scan the QR
code with your phone's Camera app. Your phone and this PC need to be on the **same
WiFi network** — this is a local-hosted backend, not cloud-deployed (see the earlier
hosting tradeoff discussion). No Mac, Xcode, or EAS build needed for this — everything
used here (`expo-audio`, `expo-sqlite`, `expo-haptics`, `react-native-svg`,
`react-native-reanimated`) runs inside the standard Expo Go app.

**Note on Expo SDK version**: this project is pinned to **SDK 54** specifically because
that's the newest version Apple has approved for the App Store release of Expo Go as of
this build (SDK 55+ aren't distributed there at all — Expo publishes those via
`eas go`/TestFlight instead, which needs an Expo account). Don't run `npx expo upgrade`
without checking this is still true, or Expo Go from the App Store will stop being able
to open the project again.

**If you're on a VPN** (this project hit this exact issue during setup): disconnect it
before running `npx expo start`, or the dev server may advertise the VPN's virtual
network address instead of your real WiFi IP, and your phone won't be able to connect.
If you need the VPN on, force the correct address instead:
`$env:EXPO_PACKAGER_HOSTNAME="<your-real-LAN-IP>"` before `npx expo start`.

**4. First launch**: the app fetches the species list from the backend automatically. If
it can't connect (wrong IP, backend not running), open the gear icon on the Gallery tab
→ Settings, and update the backend URL — the default (`http://192.168.1.39:8000`) is
this machine's LAN IP at the time this was built, but that can change (e.g. after a
router reboot); run `ipconfig` on this machine to check the current one.

## What's here

- `src/app/` — screens (expo-router file-based routing): `(tabs)/index.tsx` (Listen),
  `(tabs)/gallery.tsx` (Gallery), `result.tsx` (modal shown after an ID), `settings.tsx`,
  `species/[name].tsx` (detail + recording replay)
- `src/components/` — `RecordButton`, `Waveform`, `CelebrationEffect` (rarity-scaled
  confetti/haptics), `RarityBadge`, `SpeciesCard`
- `src/hooks/` — `use-recording` (expo-audio recording + live metering),
  `use-species-sync` (syncs the backend's species list into local SQLite on launch)
- `src/lib/` — `api.ts` (backend client), `db.ts` (SQLite schema/queries — the
  `sightings` table is your collection), `media-storage.ts` (saves recordings/spectrograms
  permanently via expo-file-system), `pending-result.ts` (hands a fresh prediction from
  the Record screen to the Result modal), `rarity.ts` (celebration intensity per tier)

## Design notes worth knowing

- **No Mac needed, by design.** Celebration effects use hand-built Reanimated animations
  rather than `react-native-skia`-based confetti, specifically so the whole app stays
  Expo-Go-compatible — Skia would require a custom dev client (`expo run:ios`, which
  needs Xcode/macOS, or a cloud EAS build). If you ever want the extra visual polish
  Skia offers and get access to a Mac or want to set up EAS Build, that's a clean
  upgrade path for `CelebrationEffect.tsx` later.
- **Rarity tiers are data, not code** — see `server/species_metadata.json` (rarity field)
  and `scripts/enrich_species_metadata.py` (`RARITY_TIERS`, the source of truth when
  regenerating). Adjusting a species' tier is a one-line edit there, not an app change.
- **The app never hardcodes species names.** Both the Gallery's full species list and
  each species' bio/photo/rarity come from `GET /species/metadata`, fetched once on
  launch and cached in SQLite. When the model gains new species after a retrain, they
  appear automatically — no app update required (see `server/README.md`'s redeploy
  section for the two steps on the backend side).
- **First-find vs. repeat-find** get different celebration intensity (see
  `CelebrationEffect`'s `firstFind` prop) — finding a species for the first time is the
  full rarity-scaled celebration; identifying one you've already collected is a lighter
  acknowledgment, so the "big moment" stays meaningful.
- **Not every recording identifies a bird, on purpose.** The model always outputs *some*
  species for any audio (a closed-set classifier can't say "none of these"), so the
  backend layers an out-of-distribution check on top (see `server/README.md`'s
  `confident`/`rejection_reasons` section). When the API returns `confident: false` —
  human speech, silence, background noise — the Result screen shows a "No confident
  match" message instead of a species card, and nothing gets saved to your collection.
