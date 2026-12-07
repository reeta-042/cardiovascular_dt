import React, { useState } from 'react';
import { Alert, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { createEhrPrior, listRecords, predict } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import type { ClinicalRecord } from '../../types/api';
import { AppText, Badge, Button, Card, EmptyState, ErrorBlock, LoadingBlock, Screen } from '../../components/ui';
import { formatDate } from '../../lib/format';
import type { EhrStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<EhrStackParamList, 'EhrRecords'>;

function recordStatus(record: ClinicalRecord): { label: string; tone: 'success' | 'warn' | 'danger' | 'default' } {
  const quality = record.quality?.record_quality;
  const conflicts = record.quality?.field_conflicts || [];
  if (conflicts.length > 0) return { label: 'needs review', tone: 'warn' };
  if (typeof quality === 'number') {
    if (quality >= 0.75) return { label: 'validated', tone: 'success' };
    if (quality >= 0.5) return { label: 'needs review', tone: 'warn' };
    return { label: 'rejected', tone: 'danger' };
  }
  return { label: String((record as any).status || 'received'), tone: 'default' };
}

export function EhrRecordsScreen({ navigation }: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const queryClient = useQueryClient();
  const [seedingId, setSeedingId] = useState<string | null>(null);

  const query = useQuery({
    queryKey: ['records', patientId],
    queryFn: () => listRecords(patientId as string),
    enabled: !!patientId,
  });

  const seedMutation = useMutation({
    mutationFn: async (recordId: string) => {
      setSeedingId(recordId);
      await createEhrPrior(patientId as string, recordId);
      await predict(patientId as string, recordId);
    },
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['analysis', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['reports', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['trends', patientId] }),
      ]);
      setSeedingId(null);
      Alert.alert('Twin updated', 'The record was used as a prior and the digital twin was re-estimated.');
    },
    onError: (error) => {
      setSeedingId(null);
      Alert.alert('Could not seed the twin', error instanceof Error ? error.message : 'Try again.');
    },
  });

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      <View style={{ flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.md }}>
        <Button label="Upload document" onPress={() => navigation.navigate('EhrUpload')} fullWidth={false} style={{ flex: 1 }} />
        <Button label="Manual entry" variant="secondary" onPress={() => navigation.navigate('EhrManualEntry')} fullWidth={false} style={{ flex: 1 }} />
      </View>

      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && query.data.records.length === 0 ? (
        <EmptyState
          title="No EHR records yet"
          message="A baseline clinic reading or lab record is required before wearable predictions can update your twin."
          action={<Button label="Add manual vitals" onPress={() => navigation.navigate('EhrManualEntry')} />}
        />
      ) : null}

      {query.data?.records.map((record) => {
        const status = recordStatus(record);
        const staticData = record.structured_static || {};
        const recordId = String(record.record_id || '');
        return (
          <Card key={recordId}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="h3">{record.source === 'ehr_upload' ? 'Uploaded document' : 'Structured entry'}</AppText>
              <Badge label={status.label} tone={status.tone} dot />
            </View>
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 3 }}>
              {formatDate(record.measurement_timestamp || (record as any).created_at)} | {recordId.slice(0, 8)}
            </AppText>

            <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginTop: spacing.sm }}>
              <MiniStat label="SBP" value={staticData.sbp as number} />
              <MiniStat label="DBP" value={staticData.dbp as number} />
              <MiniStat label="HR" value={staticData.heart_rate as number} />
              <MiniStat label="Quality" value={typeof record.quality?.record_quality === 'number' ? Math.round(Number(record.quality.record_quality) * 100) : undefined} suffix="%" />
            </View>

            {record.quality?.missing_fields && record.quality.missing_fields.length > 0 ? (
              <AppText variant="tiny" color={colors.warn} style={{ marginTop: spacing.sm }}>
                Missing: {record.quality.missing_fields.join(', ')}
              </AppText>
            ) : null}
            {record.quality?.field_conflicts && record.quality.field_conflicts.length > 0 ? (
              <AppText variant="tiny" color={colors.danger} style={{ marginTop: 4 }}>
                Conflicts: {record.quality.field_conflicts.join(', ')}
              </AppText>
            ) : null}

            <Button
              label="Use as twin prior"
              variant="secondary"
              size="sm"
              onPress={() => seedMutation.mutate(recordId)}
              loading={seedingId === recordId}
              style={{ marginTop: spacing.md }}
            />
          </Card>
        );
      })}
    </Screen>
  );
}

function MiniStat({ label, value, suffix }: { label: string; value?: number | string; suffix?: string }) {
  return (
    <View
      style={{
        backgroundColor: colors.surfaceAlt,
        borderRadius: radius.sm,
        paddingHorizontal: 10,
        paddingVertical: 6,
        minWidth: 62,
      }}
    >
      <AppText variant="tiny" color={colors.muted}>
        {label}
      </AppText>
      <AppText variant="bodyStrong">
        {value === undefined || value === null || Number.isNaN(Number(value)) ? '--' : String(value) + (suffix || '')}
      </AppText>
    </View>
  );
}
