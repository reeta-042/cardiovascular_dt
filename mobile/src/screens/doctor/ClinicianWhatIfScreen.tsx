import React, { useEffect, useState } from 'react';
import { Alert, Switch, View } from 'react-native';
import { useMutation, useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getScenarioChart, promoteScenario, runWhatIf } from '../../api/assistant';
import { getAnalysis } from '../../api/patients';
import { colors, spacing } from '../../theme';
import { AppText, Button, Card, Divider, ErrorBlock, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
import { WaveformChart } from '../../components/WaveformChart';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'ClinicianWhatIf'>;

export function ClinicianWhatIfScreen({ route }: Props) {
  const { patientId, patientName } = route.params;
  const analysis = useQuery({ queryKey: ['analysis', patientId], queryFn: () => getAnalysis(patientId) });
  const [sbp, setSbp] = useState('');
  const [dbp, setDbp] = useState('');
  const [hr, setHr] = useState('');
  const [sv, setSv] = useState('');
  const [scenario, setScenario] = useState<any>(null);
  const [chart, setChart] = useState<any>(null);
  const [notes, setNotes] = useState('');
  const [sharePatient, setSharePatient] = useState(false);
  const [shareCardiologist, setShareCardiologist] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const report = analysis.data?.report;
    if (!report) return;
    setSbp(String(Math.round(Number(report.pressure?.SBP?.value || 0))));
    setDbp(String(Math.round(Number(report.pressure?.DBP?.value || 0))));
    setHr(String(Math.round(Number(report.theta?.HR?.value || 0))));
    setSv(String(Math.round(Number(report.theta?.SV?.value || 0))));
  }, [analysis.data]);

  const runMutation = useMutation({
    mutationFn: async () => {
      const report = analysis.data?.report;
      if (!report) throw new Error('No baseline twin report is available for this patient.');
      const changes: Array<{ parameter: string; mode: 'set'; value: number }> = [];
      if (Number(sbp) !== Math.round(Number(report.pressure?.SBP?.value))) changes.push({ parameter: 'sbp', mode: 'set', value: Number(sbp) });
      if (Number(dbp) !== Math.round(Number(report.pressure?.DBP?.value))) changes.push({ parameter: 'dbp', mode: 'set', value: Number(dbp) });
      if (Number(hr) !== Math.round(Number(report.theta?.HR?.value))) changes.push({ parameter: 'heart_rate', mode: 'set', value: Number(hr) });
      if (Number(sv) !== Math.round(Number(report.theta?.SV?.value))) changes.push({ parameter: 'stroke_volume_ml', mode: 'set', value: Number(sv) });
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
      <Card tone="flat">
        <AppText variant="small" color={colors.muted}>
          Patient
        </AppText>
        <AppText variant="bodyStrong">{patientName || patientId}</AppText>
      </Card>

      <HypotheticalBanner text="Clinician simulation. Promoted scenarios appear in the patient feed and/or Tier 3 dossier with the hypothetical banner." />

      <SectionHeader title="Parameters" subtitle="Prefilled from the current twin" />
      <Card>
        {analysis.isPending ? <LoadingBlock /> : null}
        {analysis.isError ? <ErrorBlock message={(analysis.error as Error).message} onRetry={() => analysis.refetch()} /> : null}
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="SBP (mmHg)" value={sbp} onChangeText={setSbp} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="DBP (mmHg)" value={dbp} onChangeText={setDbp} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Heart rate (bpm)" value={hr} onChangeText={setHr} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="Stroke volume (mL)" value={sv} onChangeText={setSv} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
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
          <SectionHeader title="Result" subtitle="Baseline -> scenario" />
          <Card tone="accent">
            {['SBP', 'DBP', 'MAP', 'PP'].map((key) => (
              <View key={key}>
                <View style={{ flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 6 }}>
                  <AppText variant="small" color={colors.muted}>
                    {key}
                  </AppText>
                  <AppText variant="bodyStrong">
                    {baseline[key] !== undefined ? Number(baseline[key]).toFixed(1) : '--'}
                    {'  \u2192  '}
                    <AppText variant="bodyStrong" color={colors.violet}>
                      {simulated[key] !== undefined ? Number(simulated[key]).toFixed(1) : '--'}
                    </AppText>
                  </AppText>
                </View>
                <Divider />
              </View>
            ))}
            <AppText variant="small" color={colors.inkSoft} style={{ marginTop: spacing.sm, lineHeight: 19 }}>
              {scenario.explanation}
            </AppText>
          </Card>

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

          <SectionHeader title="Promote scenario" subtitle="Share with the patient or cardiologist dossier" />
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
