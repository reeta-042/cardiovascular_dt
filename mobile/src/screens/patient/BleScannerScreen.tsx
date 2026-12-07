import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listPatientDevices } from '../../api/devices';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Screen, SectionHeader } from '../../components/ui';
import { relativeTime } from '../../lib/format';
import type { WearableStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<WearableStackParamList, 'BleScanner'>;

export function BleScannerScreen(_props: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const devicesQuery = useQuery({
    queryKey: ['patient-devices', patientId],
    queryFn: () => listPatientDevices(patientId as string),
    enabled: !!patientId,
  });
  const devices = devicesQuery.data || [];

  return (
    <Screen refreshing={devicesQuery.isFetching} onRefresh={() => devicesQuery.refetch()}>
      <Card tone="accent">
        <AppText variant="h3" color={colors.accent}>
          BLE scanning needs a native build
        </AppText>
        <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6, lineHeight: 19 }}>
          Expo Go cannot load Bluetooth Low Energy modules. The scan, MTU negotiation and CTB1 reassembly code will be
          wired to react-native-ble-plx when we prebuild the dev client.
        </AppText>
      </Card>

      <SectionHeader title="Paired devices" subtitle="Credentials are provisioned by your hospital" />
      {devices.length === 0 ? (
        <Card>
          <AppText variant="small" color={colors.muted}>
            No device UUIDs returned for this patient.
          </AppText>
        </Card>
      ) : (
        devices.map((device) => (
          <Card key={device.device_id}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="bodyStrong">{device.label || device.model || 'ESP32 wearable'}</AppText>
              <Badge label={device.status} tone={device.status === 'active' ? 'success' : 'default'} dot />
            </View>
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 4 }}>
              UUID {device.device_id}
            </AppText>
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 2 }}>
              Firmware {device.firmware || 'unknown'} | last seen {relativeTime(device.last_seen_at)}
            </AppText>
          </Card>
        ))
      )}

      <Card>
        <AppText variant="h3" style={{ marginBottom: spacing.sm }}>
          What the BLE milestone adds
        </AppText>
        {[
          'Scan and filter by CardioTwin service UUID',
          'Connect, negotiate MTU, subscribe to notifications',
          'Reassemble CTB1 packets or accumulate 3,750 samples per channel',
          'CRC-32 and SHA-256 verification before upload',
          'Offline .bin queue with batch sync',
        ].map((item) => (
          <View key={item} style={{ flexDirection: 'row', marginBottom: 6 }}>
            <AppText variant="small" color={colors.accent} style={{ marginRight: 6 }}>
              {'\u2713'}
            </AppText>
            <AppText variant="small" color={colors.inkSoft} style={{ flex: 1, lineHeight: 19 }}>
              {item}
            </AppText>
          </View>
        ))}
      </Card>

      <Button label="Scan for devices (disabled)" disabled />
      <AppText variant="tiny" color={colors.muted} style={{ textAlign: 'center', marginTop: spacing.sm }}>
        Native BLE is intentionally deferred to the prebuild milestone.
      </AppText>
    </Screen>
  );
}
