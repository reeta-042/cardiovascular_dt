import React from 'react';
import { View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { listPatientDevices } from '../../api/devices';
import { listSensorUploads } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Screen, SectionHeader } from '../../components/ui';
import { ScreenIntro } from '../../components/ScreenIntro';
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
  const paired = devices.length > 0;

  return (
    <Screen refreshing={devicesQuery.isFetching} onRefresh={() => { void devicesQuery.refetch(); void uploadsQuery.refetch(); }}>
      <ScreenIntro
        kicker="Hardware"
        title="Wearable"
        subtitle="Lead-I ECG and PPG captured in 30-second windows, then solved into your twin."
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
            Paired hardware
          </AppText>
          <View style={{ flexDirection: 'row', alignItems: 'center' }}>
            <View
              style={{
                width: 6,
                height: 6,
                borderRadius: 3,
                backgroundColor: paired ? '#8FD9B6' : 'rgba(244,239,230,0.35)',
                marginRight: 6,
              }}
            />
            <AppText variant="micro" color="rgba(244,239,230,0.55)">
              {paired ? 'Paired' : 'Not paired'}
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
            }}
          >
            ESP32
          </AppText>
          <AppText variant="small" color="rgba(244,239,230,0.45)" style={{ marginLeft: 10, marginBottom: 5 }}>
            ECG + PPG · 125 Hz
          </AppText>
        </View>

        <View style={{ height: 1, backgroundColor: colors.panelLine, marginVertical: spacing.lg }} />

        {devices.length === 0 ? (
          <AppText variant="small" color="rgba(244,239,230,0.58)" style={{ lineHeight: 20 }}>
            No device is paired to your record yet. A clinician can register and pair your ESP32 from the hospital
            workspace.
          </AppText>
        ) : (
          devices.map((device, index) => (
            <View key={device.device_id} style={{ marginTop: index === 0 ? 0 : spacing.md }}>
              <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline' }}>
                <AppText variant="bodyStrong" color={colors.cream}>
                  {device.label || device.model || 'Wearable'}
                </AppText>
                <AppText variant="micro" color="rgba(244,239,230,0.45)">
                  {device.status}
                </AppText>
              </View>
              <AppText variant="micro" color="rgba(244,239,230,0.38)" style={{ marginTop: 3 }}>
                {device.device_id.slice(0, 8)} · last seen {relativeTime(device.last_seen_at)}
              </AppText>
            </View>
          ))
        )}

        <Button
          label="Open BLE scanner"
          variant="light"
          onPress={() => navigation.navigate('BleScanner')}
          style={{ marginTop: spacing.lg }}
        />
      </View>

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
            height: 96,
            borderRadius: radius.lg,
            backgroundColor: colors.surfaceAlt,
            borderWidth: 1,
            borderColor: colors.lineStrong,
            borderStyle: 'dashed',
            marginTop: spacing.md,
            alignItems: 'center',
            justifyContent: 'center',
          }}
        >
          <Ionicons name="radio-outline" size={22} color={colors.mutedLight} />
          <AppText variant="bodyStrong" color={colors.muted} style={{ marginTop: 8 }}>
            No active capture
          </AppText>
          <AppText variant="micro" color={colors.mutedLight} style={{ marginTop: 3 }}>
            30s window · 3,750 samples per channel
          </AppText>
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
          <Button label="Connect" variant="secondary" disabled fullWidth={false} style={{ flex: 1 }} onPress={() => navigation.navigate('BleScanner')} />
          <Button label="Capture 30s" disabled fullWidth={false} style={{ flex: 1 }} />
        </View>
      </Card>

      <Card tone="flat">
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <AppText variant="bodyStrong">Offline sync queue</AppText>
          <Badge label="0 pending" tone="success" />
        </View>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, lineHeight: 19 }}>
          CTB1 packets will be stored locally when the network drops and synced in batches. No packets are queued in
          this build.
        </AppText>
      </Card>

      <SectionHeader
        kicker="History"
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
            <AppText variant="micro" color={colors.muted} style={{ marginTop: 4 }}>
              {formatDateTime(upload.created_at)}
            </AppText>
          </Card>
        ))
      )}
    </Screen>
  );
}
