import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import Svg, { Circle } from 'react-native-svg';
import { listPatientDevices } from '../../api/devices';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Screen, SectionHeader } from '../../components/ui';
import { relativeTime } from '../../lib/format';
import type { WearableStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<WearableStackParamList, 'BleScanner'>;

const milestones = [
  'Scan and filter by the CardioTwin service UUID',
  'Connect, negotiate MTU, subscribe to notifications',
  'Reassemble CTB1 packets into 3,750 samples per channel',
  'Verify CRC-32 and SHA-256 before upload',
  'Queue offline .bin captures and sync in batches',
];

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
          <Circle cx={90} cy={90} r={22} stroke="rgba(211,40,60,0.35)" strokeWidth={1} fill="rgba(211,40,60,0.10)" />
        </Svg>
        <View style={{ marginTop: 44, marginBottom: 14 }}>
          <Ionicons name="bluetooth-outline" size={30} color={colors.primary} />
        </View>
        <AppText variant="kicker" color={colors.primary} style={{ marginBottom: 8 }}>
          Native module required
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
          BLE scanning arrives{'\n'}with the prebuild.
        </AppText>
        <AppText variant="small" color="rgba(244,239,230,0.56)" style={{ marginTop: 10, textAlign: 'center', lineHeight: 20, maxWidth: 300 }}>
          Expo Go cannot load Bluetooth Low Energy. Scan, MTU negotiation and packet reassembly are wired to
          react-native-ble-plx in the native milestone.
        </AppText>
        <Button label="Scan for devices" disabled variant="light" style={{ marginTop: spacing.lg }} />
        <AppText variant="micro" color="rgba(244,239,230,0.3)" style={{ marginTop: 10 }}>
          Intentionally disabled in this build
        </AppText>
      </View>

      <SectionHeader kicker="Credentials" title="Paired devices" subtitle="Provisioned by your hospital" />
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
            <AppText variant="micro" color={colors.muted} style={{ marginTop: 6, fontVariant: ['tabular-nums'] }}>
              {device.device_id}
            </AppText>
            <AppText variant="micro" color={colors.mutedLight} style={{ marginTop: 3 }}>
              Firmware {device.firmware || 'unknown'} · last seen {relativeTime(device.last_seen_at)}
            </AppText>
          </Card>
        ))
      )}

      <SectionHeader kicker="Milestone" title="What ships next" />
      <Card>
        {milestones.map((item, index) => (
          <View key={item} style={{ flexDirection: 'row', alignItems: 'flex-start', marginBottom: index === milestones.length - 1 ? 0 : 10 }}>
            <AppText variant="micro" color={colors.primary} style={{ width: 24, marginTop: 2 }}>
              {String(index + 1).padStart(2, '0')}
            </AppText>
            <AppText variant="small" color={colors.inkSoft} style={{ flex: 1, lineHeight: 19 }}>
              {item}
            </AppText>
          </View>
        ))}
      </Card>
    </Screen>
  );
}
