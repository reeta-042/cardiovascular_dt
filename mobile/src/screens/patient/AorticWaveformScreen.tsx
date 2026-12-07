import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getChart } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Card, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader } from '../../components/ui';
import { WaveformChart } from '../../components/WaveformChart';
import type { TrendsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TrendsStackParamList, 'AorticWaveform'>;

export function AorticWaveformScreen(_props: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const query = useQuery({
    queryKey: ['chart', patientId, 'baseline'],
    queryFn: () => getChart(patientId as string, 'baseline'),
    enabled: !!patientId,
  });

  const series = query.data?.series?.[0];
  const ys = series?.y || [];
  const peak = ys.length ? Math.max(...ys) : null;
  const trough = ys.length ? Math.min(...ys) : null;
  const amplitude = peak !== null && trough !== null ? peak - trough : null;

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      {query.isPending ? <LoadingBlock label="Solving the Windkessel model" /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && series ? (
        <>
          <View
            style={{
              backgroundColor: colors.panel,
              borderRadius: radius.xxl,
              borderWidth: 1,
              borderColor: colors.panelLine,
              padding: spacing.xl,
              marginBottom: spacing.md,
            }}
          >
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="kicker" color="rgba(244,239,230,0.45)">
                Aortic pressure · P(t)
              </AppText>
              <AppText variant="micro" color="rgba(244,239,230,0.42)">
                {query.data.units[String(series.name)] || 'mmHg'}
              </AppText>
            </View>

            <View style={{ flexDirection: 'row', marginTop: spacing.md, marginBottom: spacing.lg }}>
              <WaveStat label="Peak" value={peak} />
              <WaveStat label="Trough" value={trough} />
              <WaveStat label="Amplitude" value={amplitude} />
            </View>

            <WaveformChart x={series.x} y={series.y} height={210} color={colors.primary} showBaseline={false} />

            <View style={{ flexDirection: 'row', alignItems: 'flex-start', marginTop: spacing.md }}>
              <View style={{ width: 4, height: 4, borderRadius: 2, backgroundColor: colors.primary, marginTop: 6, marginRight: 8 }} />
              <AppText variant="micro" color="rgba(244,239,230,0.45)" style={{ flex: 1, lineHeight: 15 }}>
                Deterministic 0D two-element Windkessel output, downsampled for display. A model curve, not a catheter
                measurement.
              </AppText>
            </View>
          </View>

          <SectionHeader kicker="Provenance" title="Chart metadata" />
          <Card>
            <KeyValue label="Term" value={query.data.term} />
            <KeyValue label="Hypothetical" value={query.data.hypothetical ? 'Yes' : 'No'} />
            <KeyValue label="Samples plotted" value={String(series.y ? series.y.length : 0)} />
          </Card>
        </>
      ) : null}
    </Screen>
  );
}

function WaveStat({ label, value }: { label: string; value: number | null }) {
  return (
    <View style={{ flex: 1 }}>
      <AppText variant="kicker" color="rgba(244,239,230,0.4)">
        {label}
      </AppText>
      <AppText
        style={{
          fontFamily: fonts.semibold,
          fontSize: 22,
          lineHeight: 27,
          letterSpacing: -0.7,
          color: colors.cream,
          fontVariant: ['tabular-nums'],
          marginTop: 4,
        }}
      >
        {value === null ? '--' : value.toFixed(1)}
      </AppText>
    </View>
  );
}
