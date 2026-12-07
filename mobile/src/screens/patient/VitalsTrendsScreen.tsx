import React, { useState } from 'react';
import { Pressable, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { getTrends } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Button, Card, EmptyState, ErrorBlock, LoadingBlock, Screen, SectionHeader, SegmentedControl } from '../../components/ui';
import { ScreenIntro } from '../../components/ScreenIntro';
import { TrendBandChart } from '../../components/TrendChart';
import { formatNumber } from '../../lib/format';
import type { TrendsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TrendsStackParamList, 'VitalsTrends'>;
type WindowKey = '24h' | '7d' | '30d';

export function VitalsTrendsScreen({ navigation }: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const [windowKey, setWindowKey] = useState<WindowKey>('7d');
  const resolution = windowKey === '24h' ? 'hourly' : 'daily';

  const query = useQuery({
    queryKey: ['trends', patientId, windowKey],
    queryFn: () => getTrends(patientId as string, windowKey, resolution),
    enabled: !!patientId,
  });

  const summary = query.data?.summary;
  const points = query.data?.trends || [];

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      <ScreenIntro
        kicker="History"
        title="Trends"
        subtitle="How your pressure and rhythm move between visits."
      />

      <SegmentedControl
        options={[
          { value: '24h', label: '24 hours' },
          { value: '7d', label: '7 days' },
          { value: '30d', label: '30 days' },
        ]}
        value={windowKey}
        onChange={setWindowKey}
      />

      {query.isPending ? <LoadingBlock label="Loading observations" /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}

      {query.data ? (
        <>
          <View
            style={{
              backgroundColor: colors.panel,
              borderRadius: radius.xxl,
              padding: spacing.xl,
              marginBottom: spacing.md,
              borderWidth: 1,
              borderColor: colors.panelLine,
            }}
          >
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="kicker" color="rgba(244,239,230,0.45)">
                Period averages
              </AppText>
              <AppText variant="micro" color="rgba(244,239,230,0.4)">
                {summary?.total_observations || 0} observations
              </AppText>
            </View>
            <View style={{ flexDirection: 'row', marginTop: spacing.lg }}>
              <SummaryValue label="SBP" value={summary?.sbp_mean} unit="mmHg" accent />
              <SummaryValue label="DBP" value={summary?.dbp_mean} unit="mmHg" />
              <SummaryValue label="MAP" value={summary?.map_mean} unit="mmHg" />
              <SummaryValue label="HR" value={summary?.hr_mean} unit="bpm" />
            </View>
          </View>

          {points.length === 0 ? (
            <EmptyState
              title="No trend data in this window"
              message="Take a measurement or upload a clinic reading to build your trend lines."
              action={<Button label="Add an EHR reading" onPress={() => navigation.getParent()?.navigate('EhrTab' as never)} />}
            />
          ) : (
            <>
              <SectionHeader kicker="Pressure" title="Blood pressure" subtitle="Mean with min-max band" />
              <Card>
                <Legend color={colors.primary} label="Systolic" />
                <TrendBandChart
                  points={points.map((p) => ({ label: p.label, mean: p.sbp_mean, min: p.sbp_min, max: p.sbp_max }))}
                  color={colors.primary}
                />
                <View style={{ height: spacing.md }} />
                <Legend color={colors.accent} label="Diastolic" />
                <TrendBandChart
                  points={points.map((p) => ({ label: p.label, mean: p.dbp_mean, min: p.dbp_min, max: p.dbp_max }))}
                  color={colors.accent}
                />
              </Card>

              <SectionHeader kicker="Rhythm" title="Heart rate" subtitle="Mean with min-max band" />
              <Card>
                <Legend color={colors.ink} label="Heart rate" />
                <TrendBandChart
                  points={points.map((p) => ({ label: p.label, mean: p.hr_mean, min: p.hr_min, max: p.hr_max }))}
                  color={colors.ink}
                  unit="bpm"
                />
              </Card>
            </>
          )}
        </>
      ) : null}

      <Pressable
        onPress={() => navigation.navigate('AorticWaveform')}
        style={({ pressed }) => ({
          flexDirection: 'row',
          alignItems: 'center',
          backgroundColor: colors.surfaceAlt,
          borderWidth: 1,
          borderColor: colors.lineStrong,
          borderRadius: radius.xl,
          padding: spacing.lg,
          marginTop: spacing.md,
          opacity: pressed ? 0.7 : 1,
        })}
      >
        <View
          style={{
            width: 42,
            height: 42,
            borderRadius: 21,
            backgroundColor: colors.panel,
            alignItems: 'center',
            justifyContent: 'center',
            marginRight: spacing.md,
          }}
        >
          <Ionicons name="pulse-outline" size={19} color={colors.cream} />
        </View>
        <View style={{ flex: 1, paddingRight: spacing.sm }}>
          <AppText variant="bodyStrong">Aortic pressure waveform</AppText>
          <AppText variant="small" color={colors.muted} style={{ marginTop: 2, lineHeight: 18 }}>
            Inspect the model-solved P(t) curve behind your twin.
          </AppText>
        </View>
        <Ionicons name="arrow-forward" size={17} color={colors.ink} />
      </Pressable>
    </Screen>
  );
}

function SummaryValue({ label, value, unit, accent }: { label: string; value?: number | null; unit: string; accent?: boolean }) {
  return (
    <View style={{ flex: 1 }}>
      <AppText variant="kicker" color="rgba(244,239,230,0.4)">
        {label}
      </AppText>
      <AppText
        style={{
          fontFamily: fonts.semibold,
          fontSize: 25,
          lineHeight: 30,
          letterSpacing: -0.9,
          color: accent ? '#FF8B97' : colors.cream,
          fontVariant: ['tabular-nums'],
          marginTop: 5,
        }}
      >
        {formatNumber(value, 0)}
      </AppText>
      <AppText variant="micro" color="rgba(244,239,230,0.35)">
        {unit}
      </AppText>
    </View>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: 4 }}>
      <View style={{ width: 18, height: 3, borderRadius: 2, backgroundColor: color, marginRight: 6 }} />
      <AppText variant="micro" color={colors.muted}>
        {label}
      </AppText>
    </View>
  );
}
