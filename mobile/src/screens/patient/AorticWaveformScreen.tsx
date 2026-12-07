import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getChart } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Card, ErrorBlock, KeyValue, LoadingBlock, Screen } from '../../components/ui';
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

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      {query.isPending ? <LoadingBlock label="Solving Windkessel model..." /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && series ? (
        <>
          <Card>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="h3">Aortic pressure</AppText>
              <AppText variant="tiny" color={colors.muted}>
                {query.data.units[String(series.name)] || 'mmHg'}
              </AppText>
            </View>
            <WaveformChart x={series.x} y={series.y} height={220} fill={colors.primarySoft} />
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.sm }}>
              Deterministic 0D two-element Windkessel output, downsampled for display. This is a model curve, not a
              catheter measurement.
            </AppText>
          </Card>

          <Card>
            <AppText variant="h3" style={{ marginBottom: spacing.sm }}>
              Chart metadata
            </AppText>
            <KeyValue label="Term" value={query.data.term} />
            <KeyValue label="Hypothetical" value={query.data.hypothetical ? 'Yes' : 'No'} />
            <KeyValue label="Samples plotted" value={String(series.y ? series.y.length : 0)} />
          </Card>
        </>
      ) : null}
    </Screen>
  );
}
