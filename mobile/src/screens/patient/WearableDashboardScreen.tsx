import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listPatientDevices } from '../../api/devices';
import { listSensorUploads } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, KeyValue, Screen, SectionHeader } from '../../components/ui';
import { formatDateTime, relativeTime } from '../../lib/format';
import type { WearableStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<WearableStackParamList, 'WearableDashboard'>;

export function WearableDashboardScreen({ navigation }: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const devicesQuery = useQuery({
    queryKey: ['patient-devices', patientId],
    queryFn: () => listPatientDevices(patientId as string),
    enabled: !!patientId,
  });
  const uploadsQuery = useQuery({
    queryKey: ['sensor-uploads', patientId],
    queryFn: () => listSensorUploads(patientId as string, 5),
    enabled: !!patientId,
  });

  const devices = devicesQuery.data || [];
  const uploads = uploadsQuery.data?.uploads || [];

  return (
    <Screen refreshing={devicesQuery.isFetching} onRefresh={() => { void devicesQuery.refetch(); void uploadsQuery.refetch(); }}>
      <Card tone="primary">
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <View style={{ flex: 1 }}>
            <AppText variant="h2" color={colors.primaryDark}>
              ESP32 wearable
            </AppText>
            <AppText variant="small" color={colors.primary} style={{ marginTop: 4 }}>
              Lead-I ECG + PPG, 125 Hz, 30-second windows
            </AppText>
          </View>
          <Badge label={devices.length ? 'Paired' : 'Not paired'} tone={devices.length ? 'success' : 'default'} dot />
        </View>

        <View style={{ marginTop: spacing.md }}>
          {devices.length === 0 ? (
            <AppText variant="small" color={colors.inkSoft} style={{ lineHeight: 19 }}>
              No device is paired to your record yet. A clinician can register and pair your ESP32 in the hospital
              workspace.
            </AppText>
          ) : (
            devices.map((device) => (
              <View key={device.device_id} style={{ marginTop: spacing.sm }}>
                <KeyValue label={device.label || device.model || 'Wearable'} value={device.status} />
                <AppText variant="tiny" color={colors.muted}>
                  Device {device.device_id.slice(0, 8)}... | last seen {relativeTime(device.last_seen_at)}
                </AppText>
              </View>
            ))
          )}
        </View>

        <Button
          label="Open BLE scanner"
          onPress={() => navigation.navigate('BleScanner')}
          style={{ marginTop: spacing.md }}
        />
      </Card>

      <Card>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <AppText variant="h3">Live capture</AppText>
          <Badge label="Expo preview" tone="warn" />
        </View>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 6, lineHeight: 19 }}>
          Bluetooth capture requires a native prebuild (react-native-ble-plx). This Expo build ships the full capture
          UI and upload plumbing, ready for the BLE milestone.
        </AppText>
        <View
          style={{
            height: 76,
            borderRadius: radius.md,
            backgroundColor: colors.surfaceAlt,
            marginTop: spacing.md,
            alignItems: 'center',
            justifyContent: 'center',
          }}
        >
          <AppText variant="bodyStrong" color={colors.muted}>
            No active capture
          </AppText>
          <AppText variant="tiny" color={colors.muted} style={{ marginTop: 3 }}>
            30s window = 3,750 samples per channel
          </AppText>
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
          <Button label="Connect" variant="secondary" disabled fullWidth={false} style={{ flex: 1 }} onPress={() => navigation.navigate('BleScanner')} />
          <Button label="Capture 30s" disabled fullWidth={false} style={{ flex: 1 }} />
        </View>
      </Card>

      <Card tone="flat">
        <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}>
          <AppText variant="bodyStrong">Offline sync queue</AppText>
          <Badge label="0 pending" tone="success" />
        </View>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, lineHeight: 19 }}>
          CTB1 packets will be stored locally when the network drops and synced in batches. No packets are queued in
          this build.
        </AppText>
      </Card>

      <SectionHeader
        title="Recent uploads"
        action={<Button label="View all" variant="ghost" size="sm" fullWidth={false} onPress={() => navigation.navigate('UploadHistory')} />}
      />
      {uploads.length === 0 ? (
        <Card>
          <AppText variant="small" color={colors.muted}>
            No sensor uploads yet. Uploads show quality, PTT and processing status after BLE capture is enabled.
          </AppText>
        </Card>
      ) : (
        uploads.map((upload) => (
          <Card key={upload.upload_id}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}>
              <AppText variant="bodyStrong">Upload {upload.upload_id.slice(0, 8)}</AppText>
              <Badge label={upload.status || 'received'} tone="primary" />
            </View>
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 4 }}>
              {formatDateTime(upload.created_at)}
            </AppText>
          </Card>
        ))
      )}
    </Screen>
  );
}
