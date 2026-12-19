import React from 'react';
import { Alert, Linking, Platform, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import Svg, { Circle } from 'react-native-svg';
import { listPatientDevices } from '../../api/devices';
import { useAuthStore } from '../../store/authStore';
import { bleController } from '../../ble/bleController';
import { useBleStore } from '../../ble/bleStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Screen, SectionHeader } from '../../components/ui';
import { relativeTime } from '../../lib/format';
import type { WearableStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<WearableStackParamList, 'BleScanner'>;

function signalLabel(rssi: number | null): string {
  if (rssi === null) return 'Signal unknown';
  if (rssi >= -60) return 'Strong signal';
  if (rssi >= -75) return 'Good signal';
  return 'Weak signal';
}

export function BleScannerScreen({ navigation }: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const bluetooth = useBleStore((s) => s.bluetooth);
  const scanning = useBleStore((s) => s.scanning);
  const connecting = useBleStore((s) => s.connecting);
  const connected = useBleStore((s) => s.connected);
  const nearby = useBleStore((s) => s.nearby);
  const error = useBleStore((s) => s.error);
  const devicesQuery = useQuery({
    queryKey: ['patient-devices', patientId],
    queryFn: () => listPatientDevices(patientId as string),
    enabled: !!patientId,
  });
  const devices = devicesQuery.data || [];
  const matchedDevice = connected?.deviceUuid
    ? devices.find((device) => device.device_id.toLowerCase() === connected.deviceUuid?.toLowerCase())
    : undefined;

  const startScan = () => {
    void bleController.scan(false);
  };

  const connect = (id: string, name: string) => {
    Alert.alert('Connect wearable', 'Keep ' + name + ' close to your phone while it connects.', [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Connect', onPress: () => void bleController.connect(id) },
    ]);
  };

  return (
    <Screen refreshing={devicesQuery.isFetching} onRefresh={() => { void devicesQuery.refetch(); void bleController.refreshQueue(); }}>
      <View
        style={{
          backgroundColor: colors.panel,
          borderRadius: radius.xxl,
          borderWidth: 1,
          borderColor: colors.panelLine,
          padding: spacing.xl,
          alignItems: 'center',
          marginBottom: spacing.md,
          overflow: 'hidden',
        }}
      >
        <Svg width={180} height={180} style={{ position: 'absolute', top: 14 }}>
          {[80, 60, 40].map((r) => (
            <Circle key={r} cx={90} cy={90} r={r} stroke="rgba(244,239,230,0.08)" strokeWidth={1} fill="none" />
          ))}
          <Circle
            cx={90}
            cy={90}
            r={22}
            stroke={connected ? 'rgba(111,216,197,0.6)' : 'rgba(211,40,60,0.35)'}
            strokeWidth={1}
            fill={connected ? 'rgba(111,216,197,0.18)' : 'rgba(211,40,60,0.10)'}
          />
        </Svg>
        <View style={{ marginTop: 44, marginBottom: 14 }}>
          <Ionicons name={connected ? 'bluetooth' : 'bluetooth-outline'} size={30} color={connected ? '#6FD8C5' : colors.primary} />
        </View>
        <AppText variant="kicker" color={connected ? '#6FD8C5' : 'rgba(244,239,230,0.5)'} style={{ marginBottom: 8 }}>
          {connected ? 'Wearable connected' : bluetooth === 'off' ? 'Bluetooth is off' : 'Ready to find your wearable'}
        </AppText>
        <AppText
          style={{
            fontFamily: fonts.serif,
            fontSize: 29,
            lineHeight: 33,
            letterSpacing: -0.4,
            color: colors.cream,
            textAlign: 'center',
          }}
        >
          {connected
            ? connected.name
            : bluetooth === 'off'
              ? 'Turn on Bluetooth\nto find your wearable.'
              : 'A short scan finds\nyour paired wearable.'}
        </AppText>
        <AppText variant="small" color="rgba(244,239,230,0.56)" style={{ marginTop: 10, textAlign: 'center', lineHeight: 20, maxWidth: 300 }}>
          {connected
            ? 'Keep the wearable close while you record. It can stay connected while you move through the app.'
            : 'Switch the wearable on and keep it within arm\'s reach. Your care team can pair a device to your record if none is listed below.'}
        </AppText>
        {connected ? (
          <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.lg, alignSelf: 'stretch' }}>
            <Button label="Wearable screen" variant="light" onPress={() => navigation.goBack()} fullWidth={false} style={{ flex: 1 }} />
            <Button label="Disconnect" variant="secondary" onDark onPress={() => void bleController.disconnect()} fullWidth={false} style={{ flex: 1 }} />
          </View>
        ) : (
          <Button
            label={scanning ? 'Scanning...' : connecting ? 'Connecting...' : 'Scan for wearable'}
            loading={scanning || connecting}
            onPress={startScan}
            variant="light"
            style={{ marginTop: spacing.lg }}
          />
        )}
        {!connected && !scanning ? (
          <Button
            label="Show all nearby devices"
            variant="ghost"
            onDark
            size="sm"
            onPress={() => void bleController.scan(true)}
            style={{ marginTop: 6 }}
          />
        ) : null}
        {connected?.battery !== null && connected?.battery !== undefined ? (
          <AppText variant="small" color="rgba(244,239,230,0.65)" style={{ marginTop: 10 }}>
            Battery {connected.battery}% · {signalLabel(connected.rssi)}
          </AppText>
        ) : connected ? (
          <AppText variant="small" color="rgba(244,239,230,0.65)" style={{ marginTop: 10 }}>
            {signalLabel(connected.rssi)}
          </AppText>
        ) : null}
      </View>

      {error ? (
        <Card tone="danger">
          <AppText variant="bodyStrong" color={colors.danger}>
            {error}
          </AppText>
          {bluetooth === 'off' || bluetooth === 'unauthorized' ? (
            <Button
              label={bluetooth === 'unauthorized' ? 'Open settings' : 'Try again'}
              variant="secondary"
              size="sm"
              fullWidth={false}
              onPress={() => {
                if (bluetooth === 'unauthorized' && Platform.OS !== 'web') void Linking.openSettings();
                else startScan();
              }}
              style={{ marginTop: spacing.sm }}
            />
          ) : null}
        </Card>
      ) : null}

      {nearby.length > 0 && !connected ? (
        <>
          <SectionHeader kicker="Nearby" title="Wearables in range" subtitle="Tap a CardioSynX wearable to connect." />
          {nearby.map((device) => (
            <Card key={device.id}>
              <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
                <View style={{ flex: 1, paddingRight: spacing.md }}>
                  <AppText variant="bodyStrong">{device.name}</AppText>
                  <AppText variant="micro" color={colors.muted} style={{ marginTop: 4 }}>
                    {signalLabel(device.rssi)} · {device.compatible ? 'CardioSynX wearable' : 'Not recognised as a CardioSynX wearable'}
                  </AppText>
                </View>
                <Badge label={device.compatible ? 'ready' : 'other'} tone={device.compatible ? 'success' : 'default'} dot />
              </View>
              <Button
                label={device.compatible ? 'Connect' : 'Not compatible'}
                size="sm"
                variant={device.compatible ? 'primary' : 'secondary'}
                disabled={!device.compatible || connecting}
                onPress={() => connect(device.id, device.name)}
                style={{ marginTop: spacing.md }}
              />
            </Card>
          ))}
        </>
      ) : null}

      {connected ? (
        <Card tone="accent">
          <AppText variant="h3">Connection details</AppText>
          <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6, lineHeight: 19 }}>
            {matchedDevice
              ? 'Matched to ' + (matchedDevice.label || matchedDevice.model || 'your paired wearable') + '.'
              : 'This wearable is not matched to a device on your record yet. Ask your care team to pair it before recording.'}
          </AppText>
          {connected.firmware ? (
            <AppText variant="micro" color={colors.muted} style={{ marginTop: 6 }}>
              Firmware {connected.firmware}{connected.serial ? ' · Serial ' + connected.serial : ''}
            </AppText>
          ) : null}
        </Card>
      ) : null}

      <SectionHeader kicker="Your record" title="Paired devices" subtitle="Registered by your hospital" />
      {devices.length === 0 ? (
        <Card>
          <AppText variant="small" color={colors.muted}>
            No wearable is paired to your record yet. Your care team can register and pair one from the hospital workspace.
          </AppText>
        </Card>
      ) : (
        devices.map((device) => (
          <Card key={device.device_id}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="bodyStrong">{device.label || device.model || 'CardioSynX wearable'}</AppText>
              <Badge label={device.status} tone={device.status === 'active' ? 'success' : 'default'} dot />
            </View>
            <AppText variant="micro" color={colors.mutedLight} style={{ marginTop: 6 }}>
              Last used {relativeTime(device.last_seen_at)}{device.firmware ? ' · Firmware ' + device.firmware : ''}
            </AppText>
          </Card>
        ))
      )}
    </Screen>
  );
}
