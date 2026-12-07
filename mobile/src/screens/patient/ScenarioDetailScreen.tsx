import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getScenarioChart } from '../../api/assistant';
import { getScenario } from '../../api/assistant';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Card, Divider, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader } from '../../components/ui';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
import { WaveformChart } from '../../components/WaveformChart';
import type { PatientHomeStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<PatientHomeStackParamList, 'ScenarioDetail'>;

function pressuresOf(container: any): Record<string, number> {
  const pressures = container && container.pressures ? container.pressures : {};
  const out: Record<string, number> = {};
  Object.keys(pressures).forEach((key) => {
    const value = Number(pressures[key]);
    if (!Number.isNaN(value)) out[key] = value;
  });
  return out;
}

export function ScenarioDetailScreen({ route }: Props) {
  const { scenarioId } = route.params;
  const patientId = useAuthStore((s) => s.patientId);

  const scenarioQuery = useQuery({
    queryKey: ['scenario', patientId, scenarioId],
    queryFn: () => getScenario(patientId as string, scenarioId),
    enabled: !!patientId,
  });

  const chartQuery = useQuery({
    queryKey: ['scenario-chart', patientId, scenarioId],
    queryFn: () => getScenarioChart(patientId as string, scenarioId),
    enabled: !!patientId,
  });

  const result = (scenarioQuery.data?.result || {}) as Record<string, any>;
  const baseline = pressuresOf(result.baseline);
  const scenario = pressuresOf(result.scenario);
  const applied = Array.isArray(result.applied_changes) ? result.applied_changes : [];
  const series = chartQuery.data?.series || [];

  return (
    <Screen refreshing={scenarioQuery.isFetching} onRefresh={() => { void scenarioQuery.refetch(); void chartQuery.refetch(); }}>
      <HypotheticalBanner text="Simulated from your twin parameters. The scenario values below are what-if outputs, not measured blood pressure." />
      {scenarioQuery.isPending ? <LoadingBlock /> : null}
      {scenarioQuery.isError ? (
        <ErrorBlock message={(scenarioQuery.error as Error).message} onRetry={() => scenarioQuery.refetch()} />
      ) : null}

      {scenarioQuery.data ? (
        <>
          <Card>
            <AppText variant="h3">Clinician note</AppText>
            <AppText variant="body" color={colors.inkSoft} style={{ marginTop: 6, lineHeight: 21 }}>
              {scenarioQuery.data.clinician_notes || 'No note attached to this scenario.'}
            </AppText>
          </Card>

          <SectionHeader title="Baseline vs scenario" subtitle="Exact Windkessel solver output" />
          <Card>
            <View style={{ flexDirection: 'row', marginBottom: spacing.sm }}>
              <AppText variant="tiny" color={colors.muted} style={{ flex: 1 }}>
                BASELINE
              </AppText>
              <AppText variant="tiny" color={colors.violet} style={{ flex: 1, textAlign: 'right' }}>
                SCENARIO
              </AppText>
            </View>
            {['SBP', 'DBP', 'MAP', 'PP'].map((key) => (
              <View key={key}>
                <View style={{ flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 6 }}>
                  <AppText variant="small" color={colors.muted}>
                    {key}
                  </AppText>
                  <AppText variant="bodyStrong">
                    {baseline[key] !== undefined ? baseline[key].toFixed(1) : '--'}
                    {'  \u2192  '}
                    <AppText variant="bodyStrong" color={colors.violet}>
                      {scenario[key] !== undefined ? scenario[key].toFixed(1) : '--'}
                    </AppText>
                    {' mmHg'}
                  </AppText>
                </View>
                <Divider />
              </View>
            ))}
          </Card>

          {applied.length > 0 ? (
            <Card>
              <AppText variant="h3" style={{ marginBottom: spacing.sm }}>
                Applied changes
              </AppText>
              {applied.map((change: any, index: number) => (
                <KeyValue
                  key={String(index)}
                  label={String(change.parameter || 'parameter')}
                  value={String(change.old ?? '?') + ' \u2192 ' + String(change.new ?? '?') + (change.unit ? ' ' + change.unit : '')}
                />
              ))}
            </Card>
          ) : null}

          <SectionHeader title="Aortic pressure P(t)" subtitle="Overlaid baseline and scenario traces" />
          <Card>
            {chartQuery.isPending ? <LoadingBlock label="Building waveform..." /> : null}
            {series.map((item) => (
              <View key={item.name || String(Math.random())} style={{ marginBottom: spacing.md }}>
                <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: 4 }}>
                  {item.name === 'scenario' ? 'Scenario' : 'Baseline'}
                </AppText>
                <WaveformChart x={item.x} y={item.y} color={item.name === 'scenario' ? colors.violet : colors.primary} height={150} />
              </View>
            ))}
            {chartQuery.isError ? (
              <AppText variant="small" color={colors.danger}>
                Could not load the waveform.
              </AppText>
            ) : null}
          </Card>
        </>
      ) : null}
    </Screen>
  );
}
