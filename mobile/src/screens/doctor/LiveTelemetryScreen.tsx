import React, { useEffect, useRef, useState } from 'react';
import { View } from 'react-native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { WS_BASE_URL } from '../../config';
import { getAccessToken } from '../../api/session';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Button, Card, Screen, SectionHeader } from '../../components/ui';
import { WaveformChart } from '../../components/WaveformChart';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'LiveTelemetry'>;

interface Vitals {
  hr_bpm?: number;
  spo2?: number;
  temp_c?: number;
}

const statusColor: Record<string, string> = {
  open: '#8FD9B6',
  connecting: '#EEC37C',
  closed: 'rgba(244,239,230,0.4)',
  error: '#FF8B97',
};

export function LiveTelemetryScreen({ route }: Props) {
  const { patientId } = route.params;
  const [status, setStatus] = useState<'connecting' | 'open' | 'closed' | 'error'>('connecting');
  const [publishers, setPublishers] = useState(0);
  const [subscribers, setSubscribers] = useState(0);
  const [frames, setFrames] = useState(0);
  const [vitals, setVitals] = useState<Vitals>({});
  const [ecg, setEcg] = useState<number[]>([]);
  const [ppg, setPpg] = useState<number[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const socketRef = useRef<WebSocket | null>(null);
  const pingRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const connect = () => {
    const token = getAccessToken();
    if (!token) {
      setStatus('error');
      setError('No access token available. Sign in again.');
      return;
    }
    setStatus('connecting');
    setError(null);
    const url = WS_BASE_URL + '/ws/telemetry/' + patientId + '?token=' + encodeURIComponent(token) + '&role=subscriber';
    const socket = new WebSocket(url);
    socketRef.current = socket;

    socket.onopen = () => {
      setStatus('open');
      pingRef.current = setInterval(() => {
        if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'ping' }));
      }, 20000);
    };
    socket.onmessage = (event) => {
      try {
        const message = JSON.parse(String(event.data));
        if (message.type === 'connected') {
          setPublishers(Number(message.publishers || 0));
          setSubscribers(Number(message.subscribers || 0));
        } else if (message.type === 'telemetry') {
          setFrames((value) => value + 1);
          if (message.vitals) setVitals(message.vitals);
          if (Array.isArray(message.ecg)) setEcg(message.ecg.slice(-400));
          if (Array.isArray(message.ppg)) setPpg(message.ppg.slice(-400));
        }
      } catch {
        // ignore malformed frames
      }
    };
    socket.onerror = () => {
      setStatus('error');
      setError('WebSocket error. The backend may be unreachable.');
    };
    socket.onclose = () => {
      setStatus('closed');
      if (pingRef.current) clearInterval(pingRef.current);
    };
  };

  useEffect(() => {
    // Defer the first connect so socket setup never sets state synchronously in the effect.
    const timer = setTimeout(connect, 0);
    return () => {
      clearTimeout(timer);
      if (pingRef.current) clearInterval(pingRef.current);
      if (socketRef.current) socketRef.current.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [patientId, attempt]);

  const x = ecg.map((_, index) => index);

  return (
    <Screen>
      <View
        style={{
          backgroundColor: colors.panel,
          borderRadius: radius.xxl,
          borderWidth: 1,
          borderColor: colors.panelLine,
          padding: spacing.xl,
          marginBottom: spacing.md,
        }}
      >
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <AppText variant="kicker" color="rgba(244,239,230,0.45)">
            Live telemetry · WSS
          </AppText>
          <View
            style={{
              flexDirection: 'row',
              alignItems: 'center',
              borderWidth: 1,
              borderColor: 'rgba(244,239,230,0.16)',
              borderRadius: radius.pill,
              paddingHorizontal: 9,
              paddingVertical: 4,
            }}
          >
            <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: statusColor[status], marginRight: 6 }} />
            <AppText variant="micro" color="rgba(244,239,230,0.65)">
              {status}
            </AppText>
          </View>
        </View>

        <View style={{ flexDirection: 'row', marginTop: spacing.xl }}>
          <LiveVital label="Heart rate" value={vitals.hr_bpm} unit="bpm" accent />
          <LiveVital label="SpO2" value={vitals.spo2} unit="%" />
          <LiveVital label="Temperature" value={vitals.temp_c} unit="°C" decimals={1} />
        </View>

        <View style={{ flexDirection: 'row', marginTop: spacing.lg, paddingTop: spacing.md, borderTopWidth: 1, borderTopColor: colors.panelLine }}>
          <TinyStat label="Publishers" value={publishers} />
          <TinyStat label="Subscribers" value={subscribers} />
          <TinyStat label="Frames" value={frames} />
        </View>

        {error ? (
          <AppText variant="micro" color="#FF8B97" style={{ marginTop: spacing.md, lineHeight: 15 }}>
            {error}
          </AppText>
        ) : null}

        {status !== 'open' ? (
          <Button
            label={status === 'connecting' ? 'Reconnect' : 'Reconnect stream'}
            variant="light"
            size="sm"
            onPress={() => setAttempt((value) => value + 1)}
            style={{ marginTop: spacing.md }}
          />
        ) : null}
      </View>

      <SectionHeader kicker="Channel 1" title="Lead-I ECG" subtitle="Live relayed frames" />
      <Card>
        <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: 4 }}>
          <View style={{ width: 16, height: 2, borderRadius: 1, backgroundColor: colors.success, marginRight: 6 }} />
          <AppText variant="micro" color={colors.muted}>
            ECG · {ecg.length ? ecg.length + ' samples' : 'awaiting publisher'}
          </AppText>
        </View>
        <WaveformChart x={x} y={ecg} height={160} color={colors.success} />
      </Card>

      <SectionHeader kicker="Channel 2" title="PPG" subtitle="Optical pulse waveform" />
      <Card>
        <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: 4 }}>
          <View style={{ width: 16, height: 2, borderRadius: 1, backgroundColor: colors.accent, marginRight: 6 }} />
          <AppText variant="micro" color={colors.muted}>
            PPG · {ppg.length ? ppg.length + ' samples' : 'awaiting publisher'}
          </AppText>
        </View>
        <WaveformChart x={ppg.map((_, index) => index)} y={ppg} height={160} color={colors.accent} />
      </Card>

      <Card tone="flat">
        <AppText variant="small" color={colors.muted} style={{ lineHeight: 19 }}>
          The patient app publishes display-rate batches over WSS. Frames are relayed, not stored here. Start the
          publisher from the patient wearable screen once BLE capture is enabled.
        </AppText>
      </Card>
    </Screen>
  );
}

function LiveVital({
  label,
  value,
  unit,
  accent,
  decimals = 0,
}: {
  label: string;
  value?: number;
  unit: string;
  accent?: boolean;
  decimals?: number;
}) {
  return (
    <View style={{ flex: 1 }}>
      <AppText variant="kicker" color="rgba(244,239,230,0.4)">
        {label}
      </AppText>
      <View style={{ flexDirection: 'row', alignItems: 'baseline', marginTop: 5 }}>
        <AppText
          style={{
            fontFamily: fonts.semibold,
            fontSize: 30,
            lineHeight: 34,
            letterSpacing: -1.2,
            color: accent ? '#FF8B97' : colors.cream,
            fontVariant: ['tabular-nums'],
          }}
        >
          {value !== undefined ? value.toFixed(decimals) : '--'}
        </AppText>
        <AppText variant="micro" color="rgba(244,239,230,0.35)" style={{ marginLeft: 4 }}>
          {unit}
        </AppText>
      </View>
    </View>
  );
}

function TinyStat({ label, value }: { label: string; value: number }) {
  return (
    <View style={{ flex: 1 }}>
      <AppText variant="micro" color="rgba(244,239,230,0.38)">
        {label}
      </AppText>
      <AppText variant="bodyStrong" color={colors.creamSoft} style={{ marginTop: 2, fontVariant: ['tabular-nums'] }}>
        {value}
      </AppText>
    </View>
  );
}
