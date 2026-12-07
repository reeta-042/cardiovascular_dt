import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getAudit } from '../../api/patients';
import { colors, fonts, spacing } from '../../theme';
import { AppText, EmptyState, ErrorBlock, LoadingBlock, Screen } from '../../components/ui';
import { formatDateTime } from '../../lib/format';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'PatientAudit'>;

export function PatientAuditScreen({ route }: Props) {
  const { patientId } = route.params;
  const query = useQuery({ queryKey: ['audit', patientId], queryFn: () => getAudit(patientId, 200) });

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && query.data.entries.length === 0 ? (
        <EmptyState title="No audit entries" message="Clinical events for this patient will be recorded here." />
      ) : null}
      <View style={{ paddingLeft: spacing.xs }}>
        {query.data?.entries.map((entry: any, index) => {
          const last = index === (query.data?.entries.length || 0) - 1;
          return (
            <View key={String(entry.id || index)} style={{ flexDirection: 'row' }}>
              <View style={{ width: 22, alignItems: 'center' }}>
                <View
                  style={{
                    width: 9,
                    height: 9,
                    borderRadius: 5,
                    backgroundColor: index === 0 ? colors.primary : colors.lineStrong,
                    marginTop: 6,
                  }}
                />
                {!last ? <View style={{ flex: 1, width: 1, backgroundColor: colors.line, marginTop: 4 }} /> : null}
              </View>
              <View style={{ flex: 1, paddingBottom: spacing.lg, paddingLeft: spacing.sm }}>
                <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline' }}>
                  <AppText variant="bodyStrong" style={{ flex: 1, paddingRight: spacing.sm }}>
                    {entry.action || entry.kind || 'event'}
                  </AppText>
                  <AppText variant="micro" color={colors.mutedLight}>
                    {formatDateTime(entry.timestamp)}
                  </AppText>
                </View>
                <AppText variant="micro" color={colors.muted} style={{ marginTop: 3 }}>
                  {String(entry.kind || 'audit')} · actor {String(entry.actor_user_id || 'system').slice(0, 12)}
                </AppText>
                {entry.resource ? (
                  <View style={{ backgroundColor: colors.surfaceAlt, borderRadius: 9, paddingHorizontal: 9, paddingVertical: 6, marginTop: 6 }}>
                    <AppText variant="micro" color={colors.inkSoft} numberOfLines={3} style={{ fontFamily: fonts.medium }}>
                      {String(entry.resource)}
                    </AppText>
                  </View>
                ) : null}
              </View>
            </View>
          );
        })}
      </View>
    </Screen>
  );
}
