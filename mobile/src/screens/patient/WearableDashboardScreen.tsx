import React, { useEffect, useState } from 'react';
import { Alert, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listAvailableDevices, listPatientDevices, patientPairDevice, patientUnpairDevice } from '../../api/devices';
import { listSensorUploads } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { bleController } from '../../ble/bleController';
import { useBleStore } from '../../ble/bleStore';
import { CAPTURE_SECONDS } from '../../ble/constants';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Screen, SectionHeader } from '../../components/ui';
import { ScreenIntro } from '../../components/ScreenIntro';
import { LiveWaveform } from '../../components/LiveWaveform';
import { formatDateTime, relativeTime } from '../../lib/format';
import type { WearableStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<WearableStackParamList, 'WearableDashboard'>;

export function WearableDashboardScreen({ navigation }: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const queryClient = useQueryClient();
  const connected = useBleStore((s) => s.connected);
  const streaming = useBleStore((s) => s.streaming);
  const capture = useBleStore((s) => s.capture);
  const liveEcg = useBleStore((s) => s.liveEcg);
  const livePpg = useBleStore((s) => s.livePpg);
  const liveHeartRate = useBleStore((s) => s.liveHeartRate);
  const queuePending = useBleStore((s) => s.queuePending);
  const queueFailed = useBleStore((s) => s.queueFailed);
  const syncing = useBleStore((s) => s.syncing);
  const syncMessage = useBleStore((s) => s.syncMessage);
  const lastUpload = useBleStore((s) => s.lastUpload);
  const bleError = useBleStore((s) => s.error);
  const [preferredDeviceId, setPreferredDeviceId] = useState<string | null>(null);

  const devicesQuery = useQuery({
    queryKey: ['patient-devices', patientId],
    queryFn: () => listPatientDevices(patientId as string),
    enabled: !!patientId,
  });
  const availableQuery = useQuery({
    queryKey: ['available-devices', patientId],
    queryFn: () => listAvailableDevices(patientId as string),
    enabled: !!patientId,
  });
  const uploadsQuery = useQuery({
    queryKey: ['sensor-uploads', patientId],
    queryFn: () => listSensorUploads(patientId as string, 5),
    enabled: !!patientId,
  });

  const pairMutation = useMutation({
    mutationFn: (deviceId: string) => patientPairDevice(patientId as string, deviceId),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['patient-devices', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['available-devices', patientId] }),
      ]);
      Alert.alert('Wearable paired', 'This wearable is now linked to your record.');
    },
    onError: (err) => Alert.alert('Could not pair', err instanceof Error ? err.message : 'Try again.'),
  });

  const unpairMutation = useMutation({
    mutationFn: (deviceId: string) => patientUnpairDevice(patientId as string, deviceId),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['patient-devices', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['available-devices', patientId] }),
      ]);
      Alert.alert('Wearable released', 'Another patient at your clinic can now pair with this wearable.');
    },
    onError: (err) => Alert.alert('Could not release', err instanceof Error ? err.message : 'Try again.'),
  });

  const devices = (devicesQuery.data || []).filter((device) => device.status === 'active' && !device.revoked_at);
  const availableDevices = availableQuery.data || [];
  const uploads = uploadsQuery.data?.uploads || [];
  const matchedByRadio = connected?.deviceUuid
    ? devices.find((device) => device.device_id.toLowerCase() === connected.deviceUuid?.toLowerCase())
    : undefined;
  const selectedDevice =
    matchedByRadio ||
    devices.find((device) => device.device_id === preferredDeviceId) ||
    devices[0];
  const selectedDeviceId = selectedDevice?.device_id ?? null;

  useEffect(() => {
    if (lastUpload?.uploadId) {
      void uploadsQuery.refetch();
      void queryClient.invalidateQueries();
    }
    // Refetch after a new upload lands.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lastUpload?.uploadId]);

  useEffect(() => {
    if (patientId) void bleController.refreshQueue();
  }, [patientId]);

  const openScanner = () => navigation.navigate('BleScanner');

  const startCapture = () => {
    if (!connected) {
      openScanner();
      return;
    }
    if (!patientId || !selectedDevice) {
      Alert.alert('No paired wearable', 'Your care team needs to pair a wearable to your record before you can record.');
      return;
    }
    if (queueFailed > 0) {
      Alert.alert(
        'Earlier captures need attention',
        'Some saved captures were not accepted. You can still record now; check the upload history for details.',
        [
          { text: 'Cancel', style: 'cancel' },
          { text: 'Record anyway', onPress: () => void bleController.startCapture(patientId, selectedDevice.device_id) },
        ],
      );
      return;
    }
    void bleController.startCapture(patientId, selectedDevice.device_id);
  };

  const toggleLive = () => {
    if (!connected) {
      openScanner();
      return;
    }
    if (streaming) void bleController.stopLive();
    else if (patientId) void bleController.startLive(patientId);
  };

  const signalActive = streaming || capture.active;
  const seconds = Math.floor(capture.seconds);

  return (
    <Screen refreshing={devicesQuery.isFetching || availableQuery.isFetching} onRefresh={() => { void devicesQuery.refetch(); void availableQuery.refetch(); void uploadsQuery.refetch(); void bleController.refreshQueue(); }}>
      <ScreenIntro
        kicker="Wearable"
        title="Record a reading"
        subtitle="A thirty-second recording of your heart signal and pulse becomes a new reading in your twin."
      />

      <View
        style={{
          backgroundColor: colors.panel,
          borderRadius: radius.xxl,
          borderWidth: 1,
          borderColor: colors.panelLine,
          padding: spacing.xl,
          marginBottom: spacing.md,
          overflow: 'hidden',
        }}
      >
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
          <AppText variant="kicker" color="rgba(244,239,230,0.45)">
            Your wearable
          </AppText>
          <View style={{ flexDirection: 'row', alignItems: 'center' }}>
            <View
              style={{
                width: 6,
                height: 6,
                borderRadius: 3,
                backgroundColor: connected ? '#6FD8C5' : devices.length ? 'rgba(244,239,230,0.35)' : 'rgba(211,40,60,0.8)',
                marginRight: 6,
              }}
            />
            <AppText variant="micro" color="rgba(244,239,230,0.55)">
              {connected ? 'Connected' : devices.length ? 'Ready to connect' : 'Not paired'}
            </AppText>
          </View>
        </View>

        <View style={{ flexDirection: 'row', alignItems: 'flex-end', marginTop: spacing.md }}>
          <AppText
            style={{
              fontFamily: fonts.serif,
              fontSize: 34,
              lineHeight: 38,
              letterSpacing: -0.6,
              color: colors.cream,
              flex: 1,
            }}
            numberOfLines={1}
          >
            {selectedDevice?.label || selectedDevice?.model || (connected ? connected.name : 'No wearable')}
          </AppText>
          <AppText variant="small" color="rgba(244,239,230,0.45)" style={{ marginLeft: 10, marginBottom: 5 }}>
            {connected?.sampleRateHz ? 'Live signal' : 'Heart signal + pulse'}
          </AppText>
        </View>

        {devices.length > 1 ? (
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginTop: spacing.md }}>
            {devices.map((device) => {
              const selected = device.device_id === selectedDeviceId;
              return (
                <Button
                  key={device.device_id}
                  label={device.label || device.model || 'Wearable'}
                  size="sm"
                  variant={selected ? 'light' : 'secondary'}
                  onDark={!selected}
                  fullWidth={false}
                  onPress={() => setPreferredDeviceId(device.device_id)}
                />
              );
            })}
          </View>
        ) : null}

        <View style={{ height: 1, backgroundColor: colors.panelLine, marginVertical: spacing.lg }} />

        {devices.length === 0 ? (
          <AppText variant="small" color="rgba(244,239,230,0.58)" style={{ lineHeight: 20 }}>
            No wearable is paired to your record yet. A clinician can register and pair one from the hospital workspace.
          </AppText>
        ) : (
          <View style={{ gap: 6 }}>
            <AppText variant="small" color="rgba(244,239,230,0.58)" style={{ lineHeight: 20 }}>
              {connected
                ? 'Keep the wearable close. It stays connected while you use the app.'
                : 'Switch the wearable on, then connect it to record.'}
            </AppText>
            {connected?.battery !== null && connected?.battery !== undefined ? (
              <AppText variant="micro" color="rgba(244,239,230,0.36)">
                Battery {connected.battery}%{connected.firmware ? ' · Firmware ' + connected.firmware : ''}
              </AppText>
            ) : null}
          </View>
        )}

        <Button
          label={connected ? (capture.active ? 'Stop recording' : 'Record 30 seconds') : 'Connect wearable'}
          variant={capture.active ? 'danger' : 'light'}
          onPress={capture.active ? () => void bleController.cancelCapture() : startCapture}
          loading={false}
          disabled={!devices.length}
          style={{ marginTop: spacing.lg }}
        />
        <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm }}>
          <Button
            label={streaming ? 'Stop live view' : 'Live view'}
            variant="secondary"
            onDark
            size="sm"
            onPress={toggleLive}
            disabled={!connected || capture.active}
            fullWidth={false}
            style={{ flex: 1 }}
          />
          <Button label="Find wearable" variant="secondary" onDark size="sm" onPress={openScanner} fullWidth={false} style={{ flex: 1 }} />
        </View>
        {streaming ? (
          <AppText variant="micro" color="rgba(244,239,230,0.42)" style={{ marginTop: spacing.sm, lineHeight: 16 }}>
            While live view is on, your care team can watch this signal. It is shown live and not stored.
          </AppText>
        ) : null}
        {selectedDevice && !capture.active ? (
          <Button
            label="Release wearable"
            variant="ghost"
            onDark
            size="sm"
            loading={unpairMutation.isPending}
            onPress={() => unpairMutation.mutate(selectedDevice.device_id)}
            style={{ marginTop: spacing.xs }}
          />
        ) : null}
      </View>

      {availableDevices.length > 0 ? (
        <Card>
          <AppText variant="h3">Available clinic wearables</AppText>
          <AppText variant="small" color={colors.muted} style={{ marginTop: 4, marginBottom: spacing.sm }}>
            Registered by your clinic and ready to pair with your record.
          </AppText>
          {availableDevices.map((avail) => (
            <View
              key={avail.device_id}
              style={{
                flexDirection: 'row',
                alignItems: 'center',
                justifyContent: 'space-between',
                paddingVertical: spacing.sm,
                borderTopWidth: 1,
                borderTopColor: colors.line,
              }}
            >
              <View style={{ flex: 1, paddingRight: spacing.sm }}>
                <AppText variant="bodyStrong">{avail.label || avail.model || 'CardioSynX wearable'}</AppText>
                {avail.model ? (
                  <AppText variant="micro" color={colors.muted}>
                    {avail.model}
                  </AppText>
                ) : null}
              </View>
              <Button
                label="Pair to record"
                size="sm"
                fullWidth={false}
                loading={pairMutation.isPending && pairMutation.variables === avail.device_id}
                onPress={() => pairMutation.mutate(avail.device_id)}
              />
            </View>
          ))}
        </Card>
      ) : null}

      {capture.active ? (
        <Card tone="accent">
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="h3">Recording</AppText>
            <Badge label={seconds + ' / ' + CAPTURE_SECONDS + ' sec'} tone="success" dot />
          </View>
          <View style={{ height: 8, borderRadius: 4, backgroundColor: colors.surfaceSunken, marginTop: spacing.md, overflow: 'hidden' }}>
            <View
              style={{
                height: 8,
                width: Math.max(2, Math.min(100, capture.progress * 100)) + '%',
                backgroundColor: colors.accent,
                borderRadius: 4,
              }}
            />
          </View>
          <AppText variant="small" color={colors.muted} style={{ marginTop: spacing.sm, lineHeight: 19 }}>
            Keep still and breathe normally. The recording stops by itself at thirty seconds.
          </AppText>
        </Card>
      ) : null}

      {capture.error ? (
        <Card tone="danger">
          <AppText variant="bodyStrong" color={colors.danger}>
            {capture.error}
          </AppText>
        </Card>
      ) : null}

      <Card style={{ padding: spacing.md }}>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingHorizontal: spacing.xs, marginBottom: spacing.sm }}>
          <View style={{ flexDirection: 'row', alignItems: 'center' }}>
            <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: signalActive ? colors.primary : colors.mutedLight, marginRight: 7 }} />
            <AppText variant="bodyStrong">{signalActive ? 'Live signal' : 'Signal preview'}</AppText>
          </View>
          <AppText variant="small" color={colors.muted}>
            {liveHeartRate ? liveHeartRate + ' bpm' : signalActive ? 'Reading...' : 'Not recording'}
          </AppText>
        </View>
        <LiveWaveform ecg={liveEcg} ppg={livePpg} active={signalActive} height={180} />
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', paddingHorizontal: spacing.xs, marginTop: spacing.sm }}>
          <AppText variant="micro" color={colors.primary}>ECG · Heart signal</AppText>
          <AppText variant="micro" color={colors.accent}>PPG · Pulse wave</AppText>
        </View>
      </Card>

      {lastUpload ? (
        <Card tone={lastUpload.status === 'uploaded' ? 'accent' : lastUpload.status === 'queued' ? 'primary' : 'danger'}>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="h3">
              {lastUpload.status === 'uploaded' ? 'Reading uploaded' : lastUpload.status === 'queued' ? 'Reading saved' : 'Reading could not be saved'}
            </AppText>
            {lastUpload.mode ? (
              <Badge
                label={lastUpload.mode === 'cardiosynx_prior_aware' ? 'Sensor + earlier record' : 'Sensor only'}
                tone={lastUpload.mode === 'cardiosynx_prior_aware' ? 'success' : 'warn'}
              />
            ) : null}
          </View>
          {lastUpload.pressures ? (
            <AppText variant="h2" style={{ marginTop: 6 }}>
              {Math.round(lastUpload.pressures.SBP)}/{Math.round(lastUpload.pressures.DBP)} mmHg
              {typeof lastUpload.hrBpm === 'number' ? ' · ' + Math.round(lastUpload.hrBpm) + ' bpm' : ''}
            </AppText>
          ) : null}
          <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 4, lineHeight: 19 }}>
            {lastUpload.notice || lastUpload.message}
          </AppText>
          {typeof lastUpload.quality === 'number' ? (
            <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6 }}>
              Signal quality {Math.round(lastUpload.quality * 100)}%
            </AppText>
          ) : null}
          {lastUpload.status === 'queued' ? (
            <Button label="Send saved readings now" variant="secondary" size="sm" onPress={() => void bleController.syncQueue()} loading={syncing} style={{ marginTop: spacing.md }} />
          ) : null}
        </Card>
      ) : null}

      {bleError && !capture.error ? (
        <Card tone="danger">
          <AppText variant="small" color={colors.danger} style={{ lineHeight: 19 }}>
            {bleError}
          </AppText>
        </Card>
      ) : null}

      <Card tone="flat">
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <AppText variant="bodyStrong">Saved on this phone</AppText>
          <Badge
            label={queuePending === 0 ? 'all sent' : queuePending + ' waiting'}
            tone={queueFailed > 0 ? 'danger' : queuePending === 0 ? 'success' : 'warn'}
          />
        </View>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, lineHeight: 19 }}>
          {queuePending === 0
            ? 'Every reading has reached the server.'
            : 'Readings are kept on your phone when the connection drops. Send them when you are back online.'}
        </AppText>
        {syncMessage ? (
          <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6 }}>
            {syncMessage}
          </AppText>
        ) : null}
        {queuePending > 0 ? (
          <Button label="Sync now" variant="secondary" size="sm" onPress={() => void bleController.syncQueue()} loading={syncing} style={{ marginTop: spacing.md }} />
        ) : null}
      </Card>

      <SectionHeader
        kicker="History"
        title="Recent readings"
        action={<Button label="View all" variant="ghost" size="sm" fullWidth={false} onPress={() => navigation.navigate('UploadHistory')} />}
      />
      {uploads.length === 0 ? (
        <Card>
          <AppText variant="small" color={colors.muted}>
            No readings yet. Your first recording will appear here after it is processed.
          </AppText>
        </Card>
      ) : (
        uploads.map((upload) => (
          <Card key={upload.upload_id}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="bodyStrong">Reading {upload.upload_id.slice(0, 8)}</AppText>
              <Badge label={upload.status || 'received'} tone={upload.status === 'processed' ? 'success' : upload.status === 'rejected' ? 'danger' : 'primary'} />
            </View>
            <AppText variant="micro" color={colors.muted} style={{ marginTop: 4 }}>
              {formatDateTime(upload.created_at)} · {selectedDevice?.label || 'wearable'}
            </AppText>
            {typeof upload.quality === 'number' ? (
              <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6 }}>
                Signal quality {Math.round(Number(upload.quality) * 100)}%
              </AppText>
            ) : null}
          </Card>
        ))
      )}

      <AppText variant="micro" color={colors.mutedLight} style={{ textAlign: 'center', marginTop: spacing.lg, lineHeight: 16 }}>
        Last checked {relativeTime(devicesQuery.dataUpdatedAt / 1000)}
      </AppText>
    </Screen>
  );
}
