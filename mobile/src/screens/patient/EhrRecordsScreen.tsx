import React, { useState } from 'react';
import { Alert, Pressable, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { createEhrPrior, listRecords, predict } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import type { ClinicalRecord } from '../../types/api';
import { AppText, Badge, Button, Card, EmptyState, ErrorBlock, LoadingBlock, Screen } from '../../components/ui';
import { ScreenIntro } from '../../components/ScreenIntro';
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
      Alert.alert('Twin updated', 'The record was used as a starting point and your digital twin was updated.');
    },
    onError: (error) => {
      setSeedingId(null);
      Alert.alert('Could not update your twin', error instanceof Error ? error.message : 'Try again.');
    },
  });

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      <ScreenIntro
        kicker="Records"
        title="EHR & labs"
        subtitle="Clinic documents, extracted values and the readings that guide your twin."
      />

      <View style={{ flexDirection: 'row', gap: spacing.sm }}>
        <EntryTile icon="cloud-upload-outline" label="Upload document" caption="PDF or image · scanned" onPress={() => navigation.navigate('EhrUpload')} />
        <EntryTile icon="create-outline" label="Manual entry" caption="Vitals & labs" onPress={() => navigation.navigate('EhrManualEntry')} />
      </View>

      {query.isPending ? <LoadingBlock label="Loading records" /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && query.data.records.length === 0 ? (
        <EmptyState
          title="No EHR records yet"
          message="A clinic reading or lab record is needed before wearable recordings can update your twin."
          action={<Button label="Add manual vitals" onPress={() => navigation.navigate('EhrManualEntry')} />}
        />
      ) : null}

      {query.data?.records.map((record) => {
        const status = recordStatus(record);
        const staticData = record.structured_static || {};
        const recordId = String(record.record_id || '');
        const quality = typeof record.quality?.record_quality === 'number' ? Math.round(Number(record.quality.record_quality) * 100) : null;
        return (
          <Card key={recordId}>
            <View style={{ flexDirection: 'row', alignItems: 'center' }}>
              <View
                style={{
                  width: 38,
                  height: 38,
                  borderRadius: 19,
                  backgroundColor: colors.surfaceSunken,
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginRight: 12,
                }}
              >
                <Ionicons
                  name={record.source === 'ehr_upload' ? 'document-text-outline' : 'pulse-outline'}
                  size={17}
                  color={colors.inkSoft}
                />
              </View>
              <View style={{ flex: 1, paddingRight: spacing.sm }}>
                <AppText variant="h3">{record.source === 'ehr_upload' ? 'Uploaded document' : 'Structured entry'}</AppText>
                <AppText variant="micro" color={colors.muted} style={{ marginTop: 2 }}>
                  {formatDate(record.measurement_timestamp || (record as any).created_at)} · {recordId.slice(0, 8)}
                </AppText>
              </View>
              <Badge label={status.label} tone={status.tone} dot />
            </View>

            <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
              <MiniStat label="SBP" value={staticData.sbp as number} />
              <MiniStat label="DBP" value={staticData.dbp as number} />
              <MiniStat label="HR" value={staticData.heart_rate as number} />
              <MiniStat label="Quality" value={quality ?? undefined} suffix="%" />
            </View>

            {quality !== null ? (
              <View style={{ height: 2, borderRadius: 1, backgroundColor: colors.surfaceSunken, marginTop: spacing.md, overflow: 'hidden' }}>
                <View
                  style={{
                    width: Math.min(100, Math.max(2, quality)) + '%',
                    height: 2,
                    backgroundColor: quality >= 75 ? colors.success : quality >= 50 ? colors.warn : colors.danger,
                  }}
                />
              </View>
            ) : null}

            {record.quality?.missing_fields && record.quality.missing_fields.length > 0 ? (
              <AppText variant="micro" color={colors.warn} style={{ marginTop: spacing.sm }}>
                Missing: {record.quality.missing_fields.join(', ')}
              </AppText>
            ) : null}
            {record.quality?.field_conflicts && record.quality.field_conflicts.length > 0 ? (
              <AppText variant="micro" color={colors.danger} style={{ marginTop: 4 }}>
                Conflicts: {record.quality.field_conflicts.join(', ')}
              </AppText>
            ) : null}

            <Button
              label="Use as starting reading"
              variant="secondary"
              size="sm"
              onPress={() => seedMutation.mutate(recordId)}
              loading={seedingId === recordId}
              style={{ marginTop: spacing.md }}
              fullWidth={false}
            />
          </Card>
        );
      })}
    </Screen>
  );
}

function EntryTile({
  icon,
  label,
  caption,
  onPress,
}: {
  icon: keyof typeof Ionicons.glyphMap;
  label: string;
  caption: string;
  onPress: () => void;
}) {
  return (
    <Pressable
      onPress={onPress}
      style={({ pressed }) => ({
        flex: 1,
        backgroundColor: colors.panel,
        borderRadius: radius.xl,
        borderWidth: 1,
        borderColor: colors.panelLine,
        padding: spacing.lg,
        opacity: pressed ? 0.8 : 1,
      })}
    >
      <Ionicons name={icon} size={19} color={colors.cream} style={{ marginBottom: 16 }} />
      <AppText variant="bodyStrong" color={colors.cream} style={{ fontSize: 14 }}>
        {label}
      </AppText>
      <AppText variant="micro" color="rgba(244,239,230,0.42)" style={{ marginTop: 3 }}>
        {caption}
      </AppText>
    </Pressable>
  );
}

function MiniStat({ label, value, suffix }: { label: string; value?: number | string; suffix?: string }) {
  return (
    <View
      style={{
        flex: 1,
        backgroundColor: colors.surfaceAlt,
        borderRadius: radius.sm,
        paddingHorizontal: 10,
        paddingVertical: 8,
      }}
    >
      <AppText variant="micro" color={colors.muted}>
        {label}
      </AppText>
      <AppText
        style={{
          fontFamily: fonts.semibold,
          fontSize: 16,
          letterSpacing: -0.4,
          color: colors.ink,
          fontVariant: ['tabular-nums'],
          marginTop: 2,
        }}
      >
        {value === undefined || value === null || Number.isNaN(Number(value)) ? '--' : String(value) + (suffix || '')}
      </AppText>
    </View>
  );
}
