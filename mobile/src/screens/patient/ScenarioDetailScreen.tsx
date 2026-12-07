import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { getScenario, getScenarioChart } from '../../api/assistant';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Card, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader } from '../../components/ui';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
import { MarkdownText } from '../../components/MarkdownText';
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
      {scenarioQuery.isPending ? <LoadingBlock label="Loading scenario" /> : null}
      {scenarioQuery.isError ? (
        <ErrorBlock message={(scenarioQuery.error as Error).message} onRetry={() => scenarioQuery.refetch()} />
      ) : null}

      {scenarioQuery.data ? (
        <>
          <Card>
            <AppText variant="kicker" color={colors.muted} style={{ marginBottom: 6 }}>
              Clinician note
            </AppText>
            <MarkdownText
              text={scenarioQuery.data.clinician_notes || 'No note attached to this scenario.'}
              variant="body"
              color={colors.inkSoft}
              style={{ lineHeight: 22 }}
            />
          </Card>

          <SectionHeader kicker="Comparison" title="Baseline vs scenario" subtitle="Exact Windkessel solver output" />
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
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: spacing.sm }}>
              <AppText variant="kicker" color="rgba(244,239,230,0.42)">
                Pressure · mmHg
              </AppText>
              <View style={{ flexDirection: 'row', alignItems: 'center' }}>
                <View style={{ width: 12, height: 2, backgroundColor: 'rgba(244,239,230,0.35)', marginRight: 5 }} />
                <AppText variant="micro" color="rgba(244,239,230,0.4)">
                  baseline
                </AppText>
                <View style={{ width: 12, height: 2, backgroundColor: '#FF8B97', marginLeft: 10, marginRight: 5 }} />
                <AppText variant="micro" color="rgba(244,239,230,0.4)">
                  scenario
                </AppText>
              </View>
            </View>
            {['SBP', 'DBP', 'MAP', 'PP'].map((key, index) => (
              <View
                key={key}
                style={{
                  flexDirection: 'row',
                  alignItems: 'baseline',
                  paddingVertical: 11,
                  borderTopWidth: index === 0 ? 0 : 1,
                  borderTopColor: colors.panelLine,
                }}
              >
                <AppText variant="small" color="rgba(244,239,230,0.5)" style={{ width: 48 }}>
                  {key}
                </AppText>
                <AppText style={{ fontFamily: fonts.semibold, fontSize: 20, color: 'rgba(244,239,230,0.55)', fontVariant: ['tabular-nums'], width: 70 }}>
                  {baseline[key] !== undefined ? baseline[key].toFixed(1) : '--'}
                </AppText>
                <Ionicons name="arrow-forward" size={14} color="rgba(244,239,230,0.3)" style={{ marginHorizontal: 8 }} />
                <AppText style={{ fontFamily: fonts.semibold, fontSize: 22, letterSpacing: -0.6, color: '#FF8B97', fontVariant: ['tabular-nums'] }}>
                  {scenario[key] !== undefined ? scenario[key].toFixed(1) : '--'}
                </AppText>
              </View>
            ))}
          </View>

          {applied.length > 0 ? (
            <Card>
              <AppText variant="h3" style={{ marginBottom: spacing.sm }}>
                Applied changes
              </AppText>
              {applied.map((change: any, index: number) => (
                <KeyValue
                  key={String(index)}
                  label={String(change.parameter || 'parameter')}
                  value={String(change.old ?? '?') + ' → ' + String(change.new ?? '?') + (change.unit ? ' ' + change.unit : '')}
                />
              ))}
            </Card>
          ) : null}

          <SectionHeader kicker="Waveform" title="Aortic pressure P(t)" subtitle="Baseline and scenario traces" />
          <Card>
            {chartQuery.isPending ? <LoadingBlock label="Building waveform" /> : null}
            {series.map((item, index) => (
              <View key={item.name || 'series-' + String(index)} style={{ marginBottom: spacing.md }}>
                <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: 4 }}>
                  <View
                    style={{
                      width: 16,
                      height: 2,
                      borderRadius: 1,
                      backgroundColor: item.name === 'scenario' ? colors.accent : colors.primary,
                      marginRight: 6,
                    }}
                  />
                  <AppText variant="micro" color={colors.muted}>
                    {item.name === 'scenario' ? 'Scenario' : 'Baseline'}
                  </AppText>
                </View>
                <WaveformChart x={item.x} y={item.y} color={item.name === 'scenario' ? colors.accent : colors.primary} height={150} />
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
