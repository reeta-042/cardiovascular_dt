import React, { useState } from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getTrends } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, EmptyState, ErrorBlock, LoadingBlock, Screen, SectionHeader, SegmentedControl } from '../../components/ui';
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
      <SegmentedControl
        options={[
          { value: '24h', label: '24 hours' },
          { value: '7d', label: '7 days' },
          { value: '30d', label: '30 days' },
        ]}
        value={windowKey}
        onChange={setWindowKey}
      />

      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}

      {query.data ? (
        <>
          <Card tone="primary">
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="tiny" color={colors.primary} style={{ textTransform: 'uppercase' }}>
                Period averages
              </AppText>
              <Badge label={String(summary?.total_observations || 0) + ' observations'} tone="primary" />
            </View>
            <View style={{ flexDirection: 'row', marginTop: spacing.md }}>
              <SummaryValue label="SBP" value={summary?.sbp_mean} unit="mmHg" />
              <SummaryValue label="DBP" value={summary?.dbp_mean} unit="mmHg" />
              <SummaryValue label="MAP" value={summary?.map_mean} unit="mmHg" />
              <SummaryValue label="HR" value={summary?.hr_mean} unit="bpm" />
            </View>
          </Card>

          {points.length === 0 ? (
            <EmptyState
              title="No trend data in this window"
              message="Take a measurement or upload a clinic reading to build your trend lines."
              action={<Button label="Add an EHR reading" onPress={() => navigation.getParent()?.navigate('EhrTab' as never)} />}
            />
          ) : (
            <>
              <SectionHeader title="Blood pressure" subtitle="Mean with min-max band" />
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

              <SectionHeader title="Heart rate" subtitle="Mean with min-max band" />
              <Card>
                <Legend color={colors.violet} label="Heart rate" />
                <TrendBandChart
                  points={points.map((p) => ({ label: p.label, mean: p.hr_mean, min: p.hr_min, max: p.hr_max }))}
                  color={colors.violet}
                  unit="bpm"
                />
              </Card>
            </>
          )}
        </>
      ) : null}

      <Card tone="flat" style={{ marginTop: spacing.md }}>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <View style={{ flex: 1, paddingRight: spacing.md }}>
            <AppText variant="bodyStrong">Aortic pressure waveform</AppText>
            <AppText variant="small" color={colors.muted} style={{ marginTop: 3, lineHeight: 18 }}>
              Inspect the model-solved P(t) curve behind your twin.
            </AppText>
          </View>
          <Button label="Open" variant="secondary" size="sm" fullWidth={false} onPress={() => navigation.navigate('AorticWaveform')} />
        </View>
      </Card>
    </Screen>
  );
}

function SummaryValue({ label, value, unit }: { label: string; value?: number | null; unit: string }) {
  return (
    <View style={{ flex: 1 }}>
      <AppText variant="tiny" color={colors.muted}>
        {label}
      </AppText>
      <AppText variant="h2" color={colors.primaryDark}>
        {formatNumber(value, 0)}
      </AppText>
      <AppText variant="tiny" color={colors.muted}>
        {unit}
      </AppText>
    </View>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: 4 }}>
      <View style={{ width: 18, height: 3, borderRadius: 2, backgroundColor: color, marginRight: 6 }} />
      <AppText variant="tiny" color={colors.muted}>
        {label}
      </AppText>
    </View>
  );
}
