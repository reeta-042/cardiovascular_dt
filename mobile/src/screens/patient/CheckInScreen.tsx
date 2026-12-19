import React, { useEffect, useState } from 'react';
import { View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import { sendCheckIn, type CheckInResponse } from '../../api/assistant';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Chip, ErrorBlock, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';

type Topic = 'diet' | 'activity' | 'medication';

const TOPICS: { key: Topic; label: string }[] = [
  { key: 'diet', label: 'Diet & salt' },
  { key: 'activity', label: 'Physical activity' },
  { key: 'medication', label: 'Medication' },
];

export function CheckInScreen() {
  const patientId = useAuthStore((s) => s.patientId);
  const [topic, setTopic] = useState<Topic>('diet');
  const [answers, setAnswers] = useState<Record<string, unknown>>({});
  const [age, setAge] = useState<number | undefined>(undefined);
  const [skipped, setSkipped] = useState<string[]>([]);
  const [numberInput, setNumberInput] = useState('');
  const [result, setResult] = useState<CheckInResponse | null>(null);

  const mutation = useMutation({
    mutationFn: (payload: {
      nextTopic: Topic;
      nextAnswers: Record<string, unknown>;
      nextAge?: number;
      nextSkipped: string[];
    }) => {
      if (!patientId) throw new Error('No patient chart linked.');
      return sendCheckIn(patientId, {
        topic: payload.nextTopic,
        answers: payload.nextAnswers,
        age: payload.nextAge,
        skipped: payload.nextSkipped,
      });
    },
    onSuccess: (data) => {
      setResult(data);
      setNumberInput('');
    },
  });

  useEffect(() => {
    if (!patientId) return;
    mutation.mutate({ nextTopic: topic, nextAnswers: answers, nextAge: age, nextSkipped: skipped });
    // Run initial check-in when topic changes or screen mounts.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topic, patientId]);

  const submitAnswer = (field: string, value: boolean | number) => {
    if (field === 'age') {
      const nextAge = Number(value);
      setAge(nextAge);
      mutation.mutate({ nextTopic: topic, nextAnswers: answers, nextAge, nextSkipped: skipped });
      return;
    }
    const nextAnswers = { ...answers, [field]: value };
    setAnswers(nextAnswers);
    mutation.mutate({ nextTopic: topic, nextAnswers, nextAge: age, nextSkipped: skipped });
  };

  const skipQuestion = (field: string) => {
    const nextSkipped = skipped.includes(field) ? skipped : [...skipped, field];
    setSkipped(nextSkipped);
    mutation.mutate({ nextTopic: topic, nextAnswers: answers, nextAge: age, nextSkipped });
  };

  const resetInterview = (nextTopic: Topic = topic) => {
    setTopic(nextTopic);
    setAnswers({});
    setAge(undefined);
    setSkipped([]);
    setNumberInput('');
    if (nextTopic === topic) {
      mutation.mutate({ nextTopic, nextAnswers: {}, nextAge: undefined, nextSkipped: [] });
    }
  };

  const currentField = result?.question?.field;
  const isNumericField = currentField === 'age' || currentField === 'moderate_activity_minutes_week';

  const tone =
    result?.decision === 'urgent'
      ? 'danger'
      : result?.decision === 'defer'
        ? 'primary'
        : result?.decision === 'discuss'
          ? 'accent'
          : 'default';

  return (
    <Screen>
      <SectionHeader
        kicker="Guided check-in"
        title="Ask about daily care"
        subtitle="Answers are screened for warning symptoms first and stay temporary until reviewed with your clinician."
      />

      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginBottom: spacing.md }}>
        {TOPICS.map((item) => (
          <Chip
            key={item.key}
            label={item.label}
            selected={topic === item.key}
            onPress={() => resetInterview(item.key)}
          />
        ))}
      </View>

      {mutation.isPending && !result ? <LoadingBlock label="Checking safety screening..." /> : null}
      {mutation.isError ? (
        <ErrorBlock
          message={(mutation.error as Error).message}
          onRetry={() => mutation.mutate({ nextTopic: topic, nextAnswers: answers, nextAge: age, nextSkipped: skipped })}
        />
      ) : null}

      {result ? (
        <Card tone={tone}>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: spacing.sm }}>
            <Badge
              label={
                result.decision === 'urgent'
                  ? 'Urgent safety notice'
                  : result.decision === 'defer'
                    ? 'Clinician review needed'
                    : result.decision === 'discuss'
                      ? 'Care guidance'
                      : 'Screening question'
              }
              tone={
                result.decision === 'urgent'
                  ? 'danger'
                  : result.decision === 'defer'
                    ? 'warn'
                    : result.decision === 'discuss'
                      ? 'success'
                      : 'default'
              }
              dot
            />
          </View>

          <AppText variant="bodyStrong" style={{ lineHeight: 22 }}>
            {result.text}
          </AppText>

          {result.next_step ? (
            <AppText variant="small" color={colors.muted} style={{ marginTop: spacing.sm, lineHeight: 19 }}>
              {result.next_step}
            </AppText>
          ) : null}

          {result.decision === 'ask' && currentField ? (
            <View style={{ marginTop: spacing.lg }}>
              {isNumericField ? (
                <>
                  <TextField
                    label={currentField === 'age' ? 'Age (years)' : 'Minutes per week'}
                    value={numberInput}
                    onChangeText={setNumberInput}
                    keyboardType="numeric"
                    placeholder={currentField === 'age' ? 'e.g. 54' : 'e.g. 90'}
                  />
                  <View style={{ flexDirection: 'row', gap: spacing.sm }}>
                    <Button
                      label="Continue"
                      size="sm"
                      fullWidth={false}
                      style={{ flex: 1 }}
                      loading={mutation.isPending}
                      disabled={!numberInput.trim() || !Number.isFinite(Number(numberInput))}
                      onPress={() => submitAnswer(currentField, Number(numberInput))}
                    />
                    <Button
                      label="Skip"
                      variant="secondary"
                      size="sm"
                      fullWidth={false}
                      onPress={() => skipQuestion(currentField)}
                    />
                  </View>
                </>
              ) : (
                <View style={{ flexDirection: 'row', gap: spacing.sm }}>
                  <Button
                    label="Yes"
                    variant="secondary"
                    size="sm"
                    fullWidth={false}
                    style={{ flex: 1 }}
                    loading={mutation.isPending}
                    onPress={() => submitAnswer(currentField, true)}
                  />
                  <Button
                    label="No"
                    variant="primary"
                    size="sm"
                    fullWidth={false}
                    style={{ flex: 1 }}
                    loading={mutation.isPending}
                    onPress={() => submitAnswer(currentField, false)}
                  />
                  <Button
                    label="Skip"
                    variant="ghost"
                    size="sm"
                    fullWidth={false}
                    onPress={() => skipQuestion(currentField)}
                  />
                </View>
              )}
            </View>
          ) : (
            <Button
              label="Start new check-in"
              variant="secondary"
              size="sm"
              style={{ marginTop: spacing.lg }}
              onPress={() => resetInterview(topic)}
            />
          )}
        </Card>
      ) : null}
    </Screen>
  );
}
