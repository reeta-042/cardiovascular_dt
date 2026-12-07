import { DefaultTheme, type Theme } from '@react-navigation/native';

/**
 * CardioTwin visual system
 * ------------------------
 * Porcelain paper, near-black ink and one arterial accent. Data is set in
 * tabular figures, headlines in Instrument Serif. The dark "instrument" panels
 * are the only place we go cinematic, so the clinical surfaces stay calm.
 */
export const colors = {
  bg: '#F2EFE8',
  bgDeep: '#EBE6DC',
  surface: '#FFFDFA',
  surfaceAlt: '#F7F3EC',
  surfaceSunken: '#EDE7DC',

  ink: '#131418',
  inkSoft: '#3C3E45',
  muted: '#75767E',
  mutedLight: '#9A9A9F',
  line: '#E3DCD0',
  lineStrong: '#CFC6B7',

  primary: '#D3283C',
  primaryDark: '#8C1222',
  primarySoft: '#FBE8E9',
  accent: '#0B6B60',
  accentSoft: '#E3F1EE',
  accentDark: '#07443D',
  danger: '#C11F33',
  dangerSoft: '#FBE7E9',
  warn: '#9C5B07',
  warnSoft: '#F8EEDC',
  success: '#0B6B4F',
  successSoft: '#E3F1EA',

  // Legacy alias: scenarios used to be violet. They are clinical teal now.
  violet: '#0B6B60',
  violetSoft: '#E3F1EE',

  panel: '#15161B',
  panelRaised: '#1E1F26',
  panelLine: 'rgba(244, 239, 230, 0.12)',
  cream: '#F4EFE6',
  creamSoft: 'rgba(244, 239, 230, 0.62)',
  white: '#FFFFFF',
  overlay: 'rgba(19, 20, 24, 0.52)',
};

export const spacing = {
  xs: 4,
  sm: 8,
  md: 12,
  lg: 16,
  xl: 20,
  xxl: 28,
  xxxl: 36,
  huge: 48,
};

export const radius = {
  sm: 10,
  md: 14,
  lg: 20,
  xl: 28,
  xxl: 34,
  pill: 999,
};

export const fonts = {
  serif: 'PlusJakartaSans_600SemiBold',
  serifItalic: 'PlusJakartaSans_600SemiBold_Italic',
  regular: 'PlusJakartaSans_400Regular',
  medium: 'PlusJakartaSans_500Medium',
  semibold: 'PlusJakartaSans_600SemiBold',
  bold: 'PlusJakartaSans_700Bold',
  extraBold: 'PlusJakartaSans_800ExtraBold',
};

export const typography = {
  display: { fontFamily: fonts.serif, fontSize: 40, lineHeight: 42, letterSpacing: -0.6 },
  title: { fontFamily: fonts.serif, fontSize: 30, lineHeight: 34, letterSpacing: -0.3 },
  h2: { fontFamily: fonts.serif, fontSize: 25, lineHeight: 29, letterSpacing: -0.2 },
  h3: { fontFamily: fonts.semibold, fontSize: 16, lineHeight: 21 },
  body: { fontFamily: fonts.regular, fontSize: 15, lineHeight: 22 },
  bodyStrong: { fontFamily: fonts.semibold, fontSize: 15, lineHeight: 21 },
  small: { fontFamily: fonts.medium, fontSize: 13, lineHeight: 18 },
  tiny: { fontFamily: fonts.semibold, fontSize: 10, lineHeight: 14, letterSpacing: 1.1 },
  kicker: { fontFamily: fonts.bold, fontSize: 10, lineHeight: 14, letterSpacing: 1.6 },
  number: {
    fontFamily: fonts.bold,
    fontSize: 46,
    lineHeight: 48,
    letterSpacing: -1.8,
    fontVariant: ['tabular-nums' as const],
  },
  hero: {
    fontFamily: fonts.bold,
    fontSize: 56,
    lineHeight: 56,
    letterSpacing: -2.4,
    fontVariant: ['tabular-nums' as const],
  },
  mono: { fontFamily: fonts.medium, fontSize: 13, lineHeight: 18, fontVariant: ['tabular-nums' as const] },
  micro: { fontFamily: fonts.medium, fontSize: 9, lineHeight: 12, letterSpacing: 0.3 },
};

export const shadow = {
  card: {
    shadowColor: '#2A2418',
    shadowOpacity: 0.06,
    shadowRadius: 22,
    shadowOffset: { width: 0, height: 10 },
    elevation: 3,
  },
  raised: {
    shadowColor: '#1A160E',
    shadowOpacity: 0.16,
    shadowRadius: 26,
    shadowOffset: { width: 0, height: 14 },
    elevation: 10,
  },
  tabBar: {
    shadowColor: '#0A0A0C',
    shadowOpacity: 0.32,
    shadowRadius: 24,
    shadowOffset: { width: 0, height: 12 },
    elevation: 18,
  },
};

export const navTheme: Theme = {
  ...DefaultTheme,
  colors: {
    ...DefaultTheme.colors,
    primary: colors.ink,
    background: colors.bg,
    card: colors.bg,
    text: colors.ink,
    border: colors.line,
    notification: colors.primary,
  },
};
