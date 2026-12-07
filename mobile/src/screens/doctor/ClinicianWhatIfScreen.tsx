import React, { useState } from 'react';
import { Alert, Switch, View } from 'react-native';
import { useMutation, useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getScenarioChart, promoteScenario, runWhatIf } from '../../api/assistant';
import { getAnalysis } from '../../api/patients';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Button, Card, Divider, ErrorBlock, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
import { MarkdownText } from '../../components/MarkdownText';
import { WaveformChart } from '../../components/WaveformChart';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'ClinicianWhatIf'>;

export function ClinicianWhatIfScreen({ route }: Props) {
  const { patientId, patientName } = route.params;
  const analysis = useQuery({ queryKey: ['analysis', patientId], queryFn: () => getAnalysis(patientId) });
  const baselineReport = analysis.data?.report;
  const [sbpOverride, setSbpOverride] = useState<string | null>(null);
  const [dbpOverride, setDbpOverride] = useState<string | null>(null);
  const [hrOverride, setHrOverride] = useState<string | null>(null);
  const [svOverride, setSvOverride] = useState<string | null>(null);
  const sbp = sbpOverride ?? roundText(baselineReport?.pressure?.SBP?.value);
  const dbp = dbpOverride ?? roundText(baselineReport?.pressure?.DBP?.value);
  const hr = hrOverride ?? roundText(baselineReport?.theta?.HR?.value);
  const sv = svOverride ?? roundText(baselineReport?.theta?.SV?.value);
  const [scenario, setScenario] = useState<any>(null);
  const [chart, setChart] = useState<any>(null);
  const [notes, setNotes] = useState('');
  const [sharePatient, setSharePatient] = useState(false);
  const [shareCardiologist, setShareCardiologist] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runMutation = useMutation({
    mutationFn: async () => {
      const report = analysis.data?.report;
      if (!report) throw new Error('No baseline twin report is available for this patient.');
      const changes: { parameter: string; mode: 'set'; value: number }[] = [];
      if (sbp !== '' && Number(sbp) !== Math.round(Number(report.pressure?.SBP?.value))) {
        changes.push({ parameter: 'sbp', mode: 'set', value: Number(sbp) });
      }
      if (dbp !== '' && Number(dbp) !== Math.round(Number(report.pressure?.DBP?.value))) {
        changes.push({ parameter: 'dbp', mode: 'set', value: Number(dbp) });
      }
      if (hr !== '' && Number(hr) !== Math.round(Number(report.theta?.HR?.value))) {
        changes.push({ parameter: 'heart_rate', mode: 'set', value: Number(hr) });
      }
      if (sv !== '' && Number(sv) !== Math.round(Number(report.theta?.SV?.value))) {
        changes.push({ parameter: 'stroke_volume_ml', mode: 'set', value: Number(sv) });
      }
      if (changes.length === 0) throw new Error('Change at least one parameter before running the scenario.');
      const result = await runWhatIf(patientId, changes);
      const chartResult = await getScenarioChart(patientId, result.chart_id);
      return { result, chartResult };
    },
    onSuccess: ({ result, chartResult }) => {
      setScenario(result);
      setChart(chartResult);
      setError(null);
    },
    onError: (err) => setError(err instanceof Error ? err.message : 'Simulation failed.'),
  });

  const promoteMutation = useMutation({
    mutationFn: () =>
      promoteScenario(patientId, scenario.scenario_id, {
        share_with_patient: sharePatient,
        share_with_cardiologist: shareCardiologist,
        clinician_notes: notes.trim() || undefined,
      }),
    onSuccess: () => {
      Alert.alert('Scenario promoted', 'Visibility was updated for this scenario.');
      setScenario((prev: any) => prev ? { ...prev, clinician_notes: notes, promoted_to_patient: sharePatient, promoted_to_cardiologist: shareCardiologist } : prev);
    },
    onError: (err) => Alert.alert('Could not promote', err instanceof Error ? err.message : 'Try again.'),
  });

  const baseline = scenario?.baseline?.pressures || {};
  const simulated = scenario?.scenario?.pressures || {};

  return (
    <Screen>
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
        <AppText variant="kicker" color="rgba(244,239,230,0.42)" style={{ marginBottom: 8 }}>
          Clinician simulation
        </AppText>
        <AppText
          style={{
            fontFamily: fonts.serif,
            fontSize: 29,
            lineHeight: 32,
            letterSpacing: -0.4,
            color: colors.cream,
          }}
          numberOfLines={2}
        >
          {patientName || 'Patient'}
        </AppText>
        <AppText variant="micro" color="rgba(244,239,230,0.4)" style={{ marginTop: 5 }}>
          {patientId}
        </AppText>
      </View>

      <HypotheticalBanner text="Clinician simulation. Promoted scenarios appear in the patient feed and/or Tier 3 dossier with the hypothetical banner." />

      <SectionHeader kicker="Inputs" title="Parameters" subtitle="Prefilled from the current twin" />
      <Card>
        {analysis.isPending ? <LoadingBlock /> : null}
        {analysis.isError ? <ErrorBlock message={(analysis.error as Error).message} onRetry={() => analysis.refetch()} /> : null}
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="SBP (mmHg)" value={sbp} onChangeText={setSbpOverride} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="DBP (mmHg)" value={dbp} onChangeText={setDbpOverride} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Heart rate (bpm)" value={hr} onChangeText={setHrOverride} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="Stroke volume (mL)" value={sv} onChangeText={setSvOverride} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        {error ? (
          <AppText variant="small" color={colors.danger} style={{ marginBottom: spacing.sm }}>
            {error}
          </AppText>
        ) : null}
        <Button label="Run simulation" onPress={() => runMutation.mutate()} loading={runMutation.isPending} />
      </Card>

      {scenario ? (
        <>
          <SectionHeader kicker="Output" title="Result" subtitle="Baseline → scenario" />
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
              <AppText variant="kicker" color="rgba(244,239,230,0.45)">
                Pressure · mmHg
              </AppText>
              <AppText variant="micro" color="rgba(244,239,230,0.4)">
                baseline → scenario
              </AppText>
            </View>
            {['SBP', 'DBP', 'MAP', 'PP'].map((key, index) => (
              <View
                key={key}
                style={{
                  flexDirection: 'row',
                  alignItems: 'baseline',
                  paddingVertical: 10,
                  borderTopWidth: index === 0 ? 0 : 1,
                  borderTopColor: colors.panelLine,
                }}
              >
                <AppText variant="small" color="rgba(244,239,230,0.5)" style={{ width: 48 }}>
                  {key}
                </AppText>
                <AppText style={{ fontFamily: fonts.semibold, fontSize: 20, color: 'rgba(244,239,230,0.55)', fontVariant: ['tabular-nums'], width: 70 }}>
                  {baseline[key] !== undefined ? Number(baseline[key]).toFixed(1) : '--'}
                </AppText>
                <AppText variant="small" color="rgba(244,239,230,0.3)" style={{ marginHorizontal: 8 }}>
                  →
                </AppText>
                <AppText style={{ fontFamily: fonts.semibold, fontSize: 22, letterSpacing: -0.6, color: '#FF8B97', fontVariant: ['tabular-nums'] }}>
                  {simulated[key] !== undefined ? Number(simulated[key]).toFixed(1) : '--'}
                </AppText>
              </View>
            ))}
            <MarkdownText
              text={scenario.explanation}
              variant="small"
              color="rgba(244,239,230,0.58)"
              style={{ marginTop: spacing.md, lineHeight: 20 }}
            />
          </View>

          {chart && chart.series?.length > 0 ? (
            <Card>
              {chart.series.map((item: any) => (
                <View key={item.name} style={{ marginBottom: spacing.md }}>
                  <AppText variant="tiny" color={colors.muted}>
                    {item.name === 'scenario' ? 'Scenario' : 'Baseline'}
                  </AppText>
                  <WaveformChart x={item.x} y={item.y} color={item.name === 'scenario' ? colors.violet : colors.primary} height={130} />
                </View>
              ))}
            </Card>
          ) : null}

          <SectionHeader kicker="Share" title="Promote scenario" subtitle="Patient feed or cardiologist dossier" />
          <Card>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="body">Share with patient</AppText>
              <Switch value={sharePatient} onValueChange={setSharePatient} trackColor={{ true: colors.primary }} />
            </View>
            <Divider style={{ marginVertical: spacing.sm }} />
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="body">Share with cardiologist</AppText>
              <Switch value={shareCardiologist} onValueChange={setShareCardiologist} trackColor={{ true: colors.primary }} />
            </View>
            <TextField
              label="Clinician notes"
              value={notes}
              onChangeText={setNotes}
              multiline
              placeholder="Context for the care team (max 1000 chars)"
              containerStyle={{ marginTop: spacing.md }}
            />
            <Button
              label="Promote scenario"
              onPress={() => promoteMutation.mutate()}
              disabled={!sharePatient && !shareCardiologist}
              loading={promoteMutation.isPending}
            />
          </Card>
        </>
      ) : null}
    </Screen>
  );
}

function roundText(value: unknown): string {
  if (value === undefined || value === null) return '';
  const number = Number(value);
  return Number.isNaN(number) ? '' : String(Math.round(number));
}
