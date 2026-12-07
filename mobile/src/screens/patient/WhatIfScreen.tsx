import React, { useState } from 'react';
import { View } from 'react-native';
import { useMutation, useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getScenarioChart, runWhatIf, sendAssistantMessage } from '../../api/assistant';
import { getAnalysis } from '../../api/patients';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import type { AssistantMessage, ChartResponse, WhatIfScenario } from '../../types/api';
import { AppText, Button, Card, Chip, Divider, ErrorBlock, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
import { WaveformChart } from '../../components/WaveformChart';
import type { AssistantStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<AssistantStackParamList, 'WhatIf'>;

interface ChatEntry {
  role: 'user' | 'assistant';
  text: string;
}

const presets = [
  { label: '120/80', sbp: '120', dbp: '80' },
  { label: '130/85', sbp: '130', dbp: '85' },
  { label: '140/90', sbp: '140', dbp: '90' },
];

export function WhatIfScreen(_props: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const analysis = useQuery({
    queryKey: ['analysis', patientId],
    queryFn: () => getAnalysis(patientId as string),
    enabled: !!patientId,
  });

  const report = analysis.data?.report;
  const [sbp, setSbp] = useState<string | null>(null);
  const [dbp, setDbp] = useState<string | null>(null);
  const [heartRate, setHeartRate] = useState<string | null>(null);
  const [strokeVolume, setStrokeVolume] = useState<string | null>(null);
  const sbpValue = sbp ?? roundText(report?.pressure?.SBP?.value);
  const dbpValue = dbp ?? roundText(report?.pressure?.DBP?.value);
  const heartRateValue = heartRate ?? roundText(report?.theta?.HR?.value);
  const strokeVolumeValue = strokeVolume ?? roundText(report?.theta?.SV?.value);
  const [scenario, setScenario] = useState<WhatIfScenario | null>(null);
  const [chart, setChart] = useState<ChartResponse | null>(null);
  const [chatInput, setChatInput] = useState('');
  const [chat, setChat] = useState<ChatEntry[]>([]);
  const [error, setError] = useState<string | null>(null);

  const scenarioMutation = useMutation({
    mutationFn: async () => {
      if (!patientId) throw new Error('No patient selected.');
      const baseline = analysis.data?.report;
      const changes: { parameter: string; mode: 'set'; value: number }[] = [];
      const baseSbp = baseline?.pressure?.SBP?.value;
      const baseDbp = baseline?.pressure?.DBP?.value;
      const baseHr = baseline?.theta?.HR?.value;
      const baseSv = baseline?.theta?.SV?.value;
      if (baseSbp === undefined || baseSbp === null) throw new Error('Your twin needs a baseline reading before simulating.');
      if (sbpValue !== '' && Number(sbpValue) !== Math.round(Number(baseSbp))) {
        changes.push({ parameter: 'sbp', mode: 'set', value: Number(sbpValue) });
      }
      if (dbpValue !== '' && baseDbp !== undefined && baseDbp !== null && Number(dbpValue) !== Math.round(Number(baseDbp))) {
        changes.push({ parameter: 'dbp', mode: 'set', value: Number(dbpValue) });
      }
      if (heartRateValue !== '' && baseHr !== undefined && baseHr !== null && Number(heartRateValue) !== Math.round(Number(baseHr))) {
        changes.push({ parameter: 'heart_rate', mode: 'set', value: Number(heartRateValue) });
      }
      if (strokeVolumeValue !== '' && baseSv !== undefined && baseSv !== null && Number(strokeVolumeValue) !== Math.round(Number(baseSv))) {
        changes.push({ parameter: 'stroke_volume_ml', mode: 'set', value: Number(strokeVolumeValue) });
      }
      if (changes.length === 0) throw new Error('Change at least one parameter to run a simulation.');
      const result = await runWhatIf(patientId, changes);
      const chartResult = await getScenarioChart(patientId, result.chart_id);
      return { result, chartResult };
    },
    onSuccess: (data) => {
      setScenario(data.result);
      setChart(data.chartResult);
      setError(null);
    },
    onError: (err) => setError(err instanceof ApiError ? err.message : err instanceof Error ? err.message : 'Simulation failed.'),
  });

  const chatMutation = useMutation({
    mutationFn: (text: string) => sendAssistantMessage(patientId as string, text),
    onSuccess: (data: AssistantMessage) => {
      setChat((prev) => [...prev, { role: 'assistant', text: data.text }]);
    },
    onError: (err) => {
      setChat((prev) => [
        ...prev,
        { role: 'assistant', text: err instanceof ApiError ? err.message : 'The assistant is unavailable right now.' },
      ]);
    },
  });

  const send = () => {
    const text = chatInput.trim();
    if (!text) return;
    setChat((prev) => [...prev, { role: 'user', text }]);
    setChatInput('');
    chatMutation.mutate(text);
  };

  const baselinePressure = ((scenario?.baseline as any)?.pressures || {}) as Record<string, number>;
  const scenarioPressure = (scenario?.scenario as any)?.pressures || {};

  return (
    <Screen>
      <HypotheticalBanner text="Hypothetical simulation only - not a treatment recommendation. Model parameters R, C and SV are unvalidated research estimates." />

      <SectionHeader title="Ask the assistant" subtitle="Describe a change in plain language" />
      <Card>
        <View style={{ minHeight: 40 }}>
          {chat.length === 0 ? (
            <AppText variant="small" color={colors.muted} style={{ lineHeight: 19 }}>
              {'Try: "What if my blood pressure were 120/80?" or "Show my current summary." Medication and diagnosis questions return a safe unsupported response.'}
            </AppText>
          ) : (
            chat.map((entry, index) => (
              <View
                key={String(index)}
                style={{
                  alignSelf: entry.role === 'user' ? 'flex-end' : 'flex-start',
                  backgroundColor: entry.role === 'user' ? colors.primary : colors.surfaceAlt,
                  borderRadius: radius.md,
                  padding: spacing.md,
                  marginBottom: spacing.sm,
                  maxWidth: '88%',
                }}
              >
                <AppText variant="small" color={entry.role === 'user' ? colors.white : colors.inkSoft} style={{ lineHeight: 19 }}>
                  {entry.text}
                </AppText>
              </View>
            ))
          )}
        </View>
        <TextField
          value={chatInput}
          onChangeText={setChatInput}
          placeholder="Type a what-if question..."
          multiline
          containerStyle={{ marginTop: spacing.sm, marginBottom: spacing.sm }}
        />
        <Button label="Send" size="sm" onPress={send} loading={chatMutation.isPending} fullWidth={false} />
      </Card>

      <SectionHeader title="Simulate parameters" subtitle="Prefilled from your current twin" />
      <Card>
        {analysis.isPending ? <LoadingBlock label="Loading baseline..." /> : null}
        {analysis.isError ? <ErrorBlock message={(analysis.error as Error).message} onRetry={() => analysis.refetch()} /> : null}
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginBottom: spacing.md }}>
          {presets.map((preset) => (
            <Chip
              key={preset.label}
              label={preset.label}
              onPress={() => {
                setSbp(preset.sbp);
                setDbp(preset.dbp);
              }}
            />
          ))}
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="SBP (mmHg)" value={sbpValue} onChangeText={setSbp} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="DBP (mmHg)" value={dbpValue} onChangeText={setDbp} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Heart rate (bpm)" value={heartRateValue} onChangeText={setHeartRate} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="Stroke volume (mL)" value={strokeVolumeValue} onChangeText={setStrokeVolume} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        {error ? (
          <AppText variant="small" color={colors.danger} style={{ marginBottom: spacing.sm }}>
            {error}
          </AppText>
        ) : null}
        <Button label="Run simulation" onPress={() => scenarioMutation.mutate()} loading={scenarioMutation.isPending} />
      </Card>

      {scenario ? (
        <>
          <SectionHeader title="Baseline vs scenario" subtitle="Exact solver output" />
          <Card tone="accent">
            {['SBP', 'DBP', 'MAP', 'PP'].map((key) => (
              <View key={key}>
                <View style={{ flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 6 }}>
                  <AppText variant="small" color={colors.muted}>
                    {key}
                  </AppText>
                  <AppText variant="bodyStrong">
                    {baselinePressure[key] !== undefined ? Number(baselinePressure[key]).toFixed(1) : '--'}
                    {'  \u2192  '}
                    <AppText variant="bodyStrong" color={colors.violet}>
                      {scenarioPressure[key] !== undefined ? Number(scenarioPressure[key]).toFixed(1) : '--'}
                    </AppText>
                    {' mmHg'}
                  </AppText>
                </View>
                <Divider />
              </View>
            ))}
            <AppText variant="small" color={colors.inkSoft} style={{ marginTop: spacing.sm, lineHeight: 19 }}>
              {scenario.explanation}
            </AppText>
            {scenario.warnings && scenario.warnings.length > 0 ? (
              <View style={{ marginTop: spacing.sm }}>
                {scenario.warnings.map((warning) => (
                  <AppText key={warning} variant="tiny" color={colors.warn} style={{ marginTop: 2 }}>
                    {warning}
                  </AppText>
                ))}
              </View>
            ) : null}
          </Card>

          {chart && chart.series.length > 0 ? (
            <Card>
              <AppText variant="h3" style={{ marginBottom: spacing.sm }}>
                Aortic pressure P(t)
              </AppText>
              {chart.series.map((item, index) => (
                <View key={item.name || 'series-' + String(index)} style={{ marginBottom: spacing.md }}>
                  <AppText variant="tiny" color={colors.muted} style={{ marginBottom: 3 }}>
                    {item.name === 'scenario' ? 'Scenario' : 'Baseline'}
                  </AppText>
                  <WaveformChart x={item.x} y={item.y} color={item.name === 'scenario' ? colors.violet : colors.primary} height={140} />
                </View>
              ))}
            </Card>
          ) : null}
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
