import React, { useCallback, useEffect, useState } from 'react';
import { Alert, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listSensorUploads } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { bleController } from '../../ble/bleController';
import { useBleStore } from '../../ble/bleStore';
import { deleteQueuedCapture, listQueue, type QueueSummary } from '../../ble/offlineQueue';
import { colors } from '../../theme';
import { AppText, Badge, Button, Card, EmptyState, ErrorBlock, LoadingBlock, Screen, SectionHeader } from '../../components/ui';
import { formatDateTime, relativeTime } from '../../lib/format';
import type { WearableStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<WearableStackParamList, 'UploadHistory'>;

const emptyQueue: QueueSummary = { pending: 0, failed: 0, captures: [] };

export function UploadHistoryScreen(_props: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const queuePending = useBleStore((s) => s.queuePending);
  const syncing = useBleStore((s) => s.syncing);
  const syncMessage = useBleStore((s) => s.syncMessage);
  const [queue, setQueue] = useState<QueueSummary>(emptyQueue);
  const query = useQuery({
    queryKey: ['sensor-uploads-all', patientId],
    queryFn: () => listSensorUploads(patientId as string, 100),
    enabled: !!patientId,
  });

  const reloadQueue = useCallback(() => {
    void listQueue(patientId || undefined).then(setQueue).catch(() => setQueue(emptyQueue));
  }, [patientId]);

  useEffect(() => {
    reloadQueue();
    // Reload whenever a capture is added, removed or synced.
  }, [queuePending, reloadQueue]);

  const sync = () => {
    void bleController.syncQueue().then(reloadQueue);
  };

  const remove = (id: string) => {
    Alert.alert('Delete saved reading?', 'This removes the copy stored on this phone. It cannot be recovered here.', [
      { text: 'Cancel', style: 'cancel' },
      {
        text: 'Delete',
        style: 'destructive',
        onPress: () => {
          void deleteQueuedCapture(id).then(async () => {
            await bleController.refreshQueue();
            reloadQueue();
          });
        },
      },
    ]);
  };

  return (
    <Screen
      refreshing={query.isFetching}
      onRefresh={() => {
        void query.refetch();
        reloadQueue();
        void bleController.refreshQueue();
      }}
    >
      {queue.pending > 0 ? (
        <>
          <SectionHeader
            kicker="On this phone"
            title={queue.pending + (queue.pending === 1 ? ' reading waiting' : ' readings waiting')}
            subtitle="These recordings have not reached the server yet."
            action={<Button label="Sync now" size="sm" fullWidth={false} onPress={sync} loading={syncing} />}
          />
          {syncMessage ? (
            <Card tone="flat">
              <AppText variant="small" color={colors.inkSoft}>{syncMessage}</AppText>
            </Card>
          ) : null}
          {queue.captures.map((entry) => (
            <Card key={entry.id} tone={entry.lastError ? 'danger' : 'primary'}>
              <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
                <AppText variant="bodyStrong">{formatDateTime(entry.createdAt / 1000)}</AppText>
                <Badge label={entry.lastError ? 'needs attention' : 'saved'} tone={entry.lastError ? 'danger' : 'warn'} dot />
              </View>
              <AppText variant="micro" color={colors.muted} style={{ marginTop: 4 }}>
                {Math.floor(entry.ecgCount / Math.max(1, entry.sampleRateHz))}s recording · {Math.round(entry.bytes / 1024)} KB
              </AppText>
              {entry.lastError ? (
                <AppText variant="small" color={colors.danger} style={{ marginTop: 6, lineHeight: 18 }}>
                  {entry.lastError}
                </AppText>
              ) : null}
              <View style={{ flexDirection: 'row', gap: 8, marginTop: 8 }}>
                <Button label="Delete capture" size="sm" variant="secondary" fullWidth={false} onPress={() => remove(entry.id)} />
              </View>
            </Card>
          ))}
        </>
      ) : null}

      <SectionHeader kicker="Server" title="Processed readings" subtitle="Recordings the server has received." />
      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && query.data.uploads.length === 0 ? (
        <EmptyState title="No processed readings" message="Readings appear here after a recording is uploaded and processed." />
      ) : null}
      {query.data?.uploads.map((upload) => (
        <Card key={upload.upload_id}>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="bodyStrong">Reading {upload.upload_id.slice(0, 8)}</AppText>
            <Badge
              label={upload.status || 'received'}
              tone={upload.status === 'processed' ? 'success' : upload.status === 'rejected' ? 'danger' : 'primary'}
            />
          </View>
          <AppText variant="tiny" color={colors.muted} style={{ marginTop: 4 }}>
            {formatDateTime(upload.created_at)} · {upload.device_id ? 'device ' + upload.device_id.slice(0, 8) : 'wearable'}
          </AppText>
          {typeof upload.quality === 'number' ? (
            <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6 }}>
              Signal quality {Math.round(Number(upload.quality) * 100)}%
            </AppText>
          ) : null}
          {upload.status === 'rejected' && typeof upload.error_message === 'string' ? (
            <AppText variant="small" color={colors.danger} style={{ marginTop: 6, lineHeight: 18 }}>
              {upload.error_message}
            </AppText>
          ) : null}
        </Card>
      ))}
      {query.data && query.data.uploads.length > 0 ? (
        <AppText variant="micro" color={colors.mutedLight} style={{ textAlign: 'center', marginTop: 8 }}>
          Updated {relativeTime(query.dataUpdatedAt / 1000)}
        </AppText>
      ) : null}
    </Screen>
  );
}
