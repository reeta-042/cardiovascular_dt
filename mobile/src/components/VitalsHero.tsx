import React from 'react';
import { View } from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';
import { colors, fonts, radius, spacing } from '../theme';
import { AppText } from './ui';
import { BpCategoryBadge } from './BpCategoryBadge';
import { PulseTrace } from './PulseTrace';

/**
 * The one cinematic surface in the app: the live twin. Everything else stays
 * porcelain and quiet so this reads like an instrument reading, not a dashboard.
 */
export function VitalsHero({
  sbp,
  dbp,
  hr,
  map,
  pp,
  category,
  updatedAt,
  flagCount = 0,
  onPress,
}: {
  sbp: number | null;
  dbp: number | null;
  hr: number | null;
  map: number | null;
  pp: number | null;
  category?: string | null;
  updatedAt?: string;
  flagCount?: number;
  onPress?: () => void;
}) {
  return (
    <View
      style={{
        borderRadius: radius.xxl,
        overflow: 'hidden',
        backgroundColor: colors.panel,
        borderWidth: 1,
        borderColor: colors.panelLine,
        marginBottom: spacing.md,
      }}
    >
      <LinearGradient
        colors={['rgba(211,40,60,0.30)', 'rgba(21,22,27,0.0)', 'rgba(11,107,96,0.16)']}
        start={{ x: 1, y: 0 }}
        end={{ x: 0, y: 1 }}
        style={{ padding: spacing.xl }}
      >
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
          <View style={{ flexDirection: 'row', alignItems: 'center' }}>
            <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: colors.primary, marginRight: 8 }} />
            <AppText variant="kicker" color="rgba(244,239,230,0.62)">
              Live twin
            </AppText>
          </View>
          <AppText variant="micro" color="rgba(244,239,230,0.42)">
            {updatedAt || 'Not yet calibrated'}
          </AppText>
        </View>

        <View style={{ flexDirection: 'row', alignItems: 'flex-end', marginTop: spacing.lg }}>
          <AppText style={styles.bigNumber} color={colors.cream}>
            {sbp === null ? '--' : Math.round(sbp)}
          </AppText>
          <AppText style={styles.slash} color="rgba(244,239,230,0.30)">
            /
          </AppText>
          <AppText style={styles.bigNumber} color={colors.cream}>
            {dbp === null ? '--' : Math.round(dbp)}
          </AppText>
          <View style={{ marginLeft: 10, paddingBottom: 10 }}>
            <AppText variant="small" color="rgba(244,239,230,0.5)">
              mmHg
            </AppText>
            <AppText variant="micro" color="rgba(244,239,230,0.34)" style={{ marginTop: 2 }}>
              estimated
            </AppText>
          </View>
        </View>

        <View style={{ flexDirection: 'row', alignItems: 'center', marginTop: spacing.md, flexWrap: 'wrap', gap: 8 }}>
          <BpCategoryBadge category={category} onDark large />
          {flagCount > 0 ? (
            <View
              style={{
                flexDirection: 'row',
                alignItems: 'center',
                borderRadius: radius.pill,
                borderWidth: 1,
                borderColor: 'rgba(211,40,60,0.5)',
                backgroundColor: 'rgba(211,40,60,0.14)',
                paddingHorizontal: 10,
                paddingVertical: 5,
              }}
            >
              <AppText variant="tiny" color="#FF9AA4">
                {flagCount + (flagCount === 1 ? ' flag' : ' flags')}
              </AppText>
            </View>
          ) : null}
        </View>

        <View style={{ flexDirection: 'row', marginTop: spacing.xl }}>
          <HeroStat label="MAP" value={map} unit="mmHg" />
          <HeroStat label="Pulse pressure" value={pp} unit="mmHg" />
          <HeroStat label="Heart rate" value={hr} unit="bpm" />
        </View>

        <View style={{ marginTop: spacing.lg, marginHorizontal: -spacing.xs }}>
          <PulseTrace height={42} color={colors.primary} dim="rgba(244,239,230,0.08)" />
        </View>
      </LinearGradient>
    </View>
  );
}

function HeroStat({ label, value, unit }: { label: string; value: number | null; unit: string }) {
  return (
    <View style={{ flex: 1 }}>
      <AppText variant="kicker" color="rgba(244,239,230,0.4)" numberOfLines={1}>
        {label}
      </AppText>
      <View style={{ flexDirection: 'row', alignItems: 'baseline', marginTop: 5 }}>
        <AppText
          style={{
            fontFamily: fonts.semibold,
            fontSize: 21,
            letterSpacing: -0.6,
            color: colors.cream,
            fontVariant: ['tabular-nums'],
          }}
        >
          {value === null ? '--' : Math.round(value)}
        </AppText>
        <AppText variant="micro" color="rgba(244,239,230,0.4)" style={{ marginLeft: 4 }}>
          {unit}
        </AppText>
      </View>
    </View>
  );
}

const styles = {
  bigNumber: {
    fontFamily: fonts.semibold,
    fontSize: 66,
    lineHeight: 68,
    letterSpacing: -3.2,
    fontVariant: ['tabular-nums' as const],
  },
  slash: {
    fontFamily: fonts.serif,
    fontSize: 54,
    lineHeight: 64,
    marginHorizontal: 4,
  },
};
