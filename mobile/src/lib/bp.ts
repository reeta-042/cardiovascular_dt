import { colors } from '../theme';
import type { BpCategory } from '../types/api';

export interface BpVisual {
  label: string;
  fg: string;
  bg: string;
  border: string;
}

const map: Record<string, BpVisual> = {
  Normal: { label: 'Normal', fg: colors.success, bg: colors.successSoft, border: '#A9E3C4' },
  Elevated: { label: 'Elevated', fg: colors.warn, bg: colors.warnSoft, border: '#F5D08B' },
  'Hypertension Stage 1': { label: 'Stage 1', fg: '#B54708', bg: '#FFEAD5', border: '#F5C28A' },
  'Hypertension Stage 2': { label: 'Stage 2', fg: colors.danger, bg: colors.dangerSoft, border: '#F5B5AE' },
  'Hypertensive Crisis': { label: 'Crisis', fg: colors.white, bg: colors.danger, border: colors.danger },
  Unclassified: { label: 'Unclassified', fg: colors.muted, bg: colors.surfaceAlt, border: colors.line },
};

export function bpVisual(category?: string | null): BpVisual {
  if (!category) return map.Unclassified;
  return map[category] ?? { label: category, fg: colors.muted, bg: colors.surfaceAlt, border: colors.line };
}

export function categoryFromSbpDbp(sbp: number, dbp: number): BpCategory {
  if (sbp >= 180 || dbp >= 120) return 'Hypertensive Crisis';
  if (sbp >= 140 || dbp >= 90) return 'Hypertension Stage 2';
  if (sbp >= 130 || dbp >= 80) return 'Hypertension Stage 1';
  if (sbp >= 120) return 'Elevated';
  return 'Normal';
}

export const RISK_ORDER: Record<string, number> = {
  'Hypertensive Crisis': 0,
  Crisis: 0,
  'Hypertension Stage 2': 1,
  'Stage 2': 1,
  Elevated: 3,
  'Stage 1': 2,
  'Hypertension Stage 1': 2,
  Normal: 4,
  Unknown: 5,
};
