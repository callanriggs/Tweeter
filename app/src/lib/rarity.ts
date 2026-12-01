import { RarityColors, RarityTier, RarityTiers } from '@/constants/theme';

export { RarityTiers, RarityColors };
export type { RarityTier };

/** Celebration intensity per tier -- consumed by CelebrationEffect. Confetti piece counts
 * and burst counts scale up the rarity ladder; haptic patterns get progressively stronger. */
export const CelebrationConfig: Record<
  RarityTier,
  { confettiPieces: number; bursts: number; haptic: 'light' | 'medium' | 'heavy' | 'success'; glow: boolean; durationMs: number }
> = {
  Common: { confettiPieces: 18, bursts: 1, haptic: 'light', glow: false, durationMs: 1200 },
  Uncommon: { confettiPieces: 40, bursts: 1, haptic: 'medium', glow: false, durationMs: 1800 },
  Rare: { confettiPieces: 70, bursts: 2, haptic: 'heavy', glow: true, durationMs: 2400 },
  Epic: { confettiPieces: 110, bursts: 3, haptic: 'success', glow: true, durationMs: 3200 },
  Legendary: { confettiPieces: 160, bursts: 5, haptic: 'success', glow: true, durationMs: 4200 },
};

export function rarityRank(tier: RarityTier): number {
  return RarityTiers.indexOf(tier);
}
