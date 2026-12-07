import { DefaultTheme, type Theme } from '@react-navigation/native';

export const colors = {
  bg: '#F3F6FA',
  surface: '#FFFFFF',
  surfaceAlt: '#EAF1F8',
  ink: '#101828',
  inkSoft: '#344054',
  muted: '#667085',
  line: '#DCE4EE',
  primary: '#0B6BCB',
  primaryDark: '#084C91',
  primarySoft: '#E4F0FC',
  accent: '#0E7C6B',
  accentSoft: '#E3F5F0',
  danger: '#B42318',
  dangerSoft: '#FDECEA',
  warn: '#B54708',
  warnSoft: '#FFF3E0',
  success: '#067647',
  successSoft: '#E7F6EE',
  violet: '#6941C6',
  violetSoft: '#F1EBFD',
  white: '#FFFFFF',
  overlay: 'rgba(16, 24, 40, 0.45)',
};

export const spacing = {
  xs: 4,
  sm: 8,
  md: 12,
  lg: 16,
  xl: 20,
  xxl: 28,
  xxxl: 36,
};

export const radius = {
  sm: 8,
  md: 12,
  lg: 16,
  xl: 22,
  pill: 999,
};

export const typography = {
  hero: { fontSize: 38, fontWeight: '800' as const, letterSpacing: -1 },
  title: { fontSize: 24, fontWeight: '800' as const, letterSpacing: -0.4 },
  h2: { fontSize: 19, fontWeight: '700' as const },
  h3: { fontSize: 16, fontWeight: '700' as const },
  body: { fontSize: 15, fontWeight: '400' as const },
  bodyStrong: { fontSize: 15, fontWeight: '600' as const },
  small: { fontSize: 13, fontWeight: '500' as const },
  tiny: { fontSize: 11, fontWeight: '600' as const, letterSpacing: 0.4 },
};

export const shadow = {
  card: {
    shadowColor: '#0B2239',
    shadowOpacity: 0.06,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 4 },
    elevation: 2,
  },
};

export const navTheme: Theme = {
  ...DefaultTheme,
  colors: {
    ...DefaultTheme.colors,
    primary: colors.primary,
    background: colors.bg,
    card: colors.surface,
    text: colors.ink,
    border: colors.line,
    notification: colors.danger,
  },
};
