import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getAudit } from '../../api/patients';
import { colors, spacing } from '../../theme';
import { AppText, Badge, Card, EmptyState, ErrorBlock, LoadingBlock, Screen } from '../../components/ui';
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
      {query.data?.entries.map((entry: any, index) => (
        <Card key={String(entry.id || index)}>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="bodyStrong">{entry.action || entry.kind || 'event'}</AppText>
            <Badge label={String(entry.kind || 'audit')} tone="default" />
          </View>
          <AppText variant="tiny" color={colors.muted} style={{ marginTop: 4 }}>
            {formatDateTime(entry.timestamp)} | actor {String(entry.actor_user_id || 'system').slice(0, 12)}
          </AppText>
          {entry.resource ? (
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 2 }}>
              {String(entry.resource)}
            </AppText>
          ) : null}
        </Card>
      ))}
    </Screen>
  );
}
