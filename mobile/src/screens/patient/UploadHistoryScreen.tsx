import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listSensorUploads } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Badge, Card, EmptyState, ErrorBlock, LoadingBlock, Screen } from '../../components/ui';
import { formatDateTime } from '../../lib/format';
import type { WearableStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<WearableStackParamList, 'UploadHistory'>;

export function UploadHistoryScreen(_props: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const query = useQuery({
    queryKey: ['sensor-uploads-all', patientId],
    queryFn: () => listSensorUploads(patientId as string, 100),
    enabled: !!patientId,
  });

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && query.data.uploads.length === 0 ? (
        <EmptyState title="No processed packets" message="Uploads will appear here after capture and server processing." />
      ) : null}
      {query.data?.uploads.map((upload) => (
        <Card key={upload.upload_id}>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="bodyStrong">Packet {upload.upload_id.slice(0, 8)}</AppText>
            <Badge label={upload.status || 'received'} tone="primary" />
          </View>
          <AppText variant="tiny" color={colors.muted} style={{ marginTop: 4 }}>
            {formatDateTime(upload.created_at)} | device {upload.device_id ? upload.device_id.slice(0, 8) : '--'}
          </AppText>
          {typeof upload.quality === 'number' ? (
            <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6 }}>
              Signal quality {(Number(upload.quality) * 100).toFixed(0)}%
            </AppText>
          ) : null}
        </Card>
      ))}
    </Screen>
  );
}
