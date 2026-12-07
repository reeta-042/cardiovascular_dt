import React, { useEffect, useRef, useState } from 'react';
import { View } from 'react-native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { WS_BASE_URL } from '../../config';
import { getAccessToken } from '../../api/session';
import { colors, spacing } from '../../theme';
import { AppText, Badge, Button, Card, KeyValue, Screen, SectionHeader } from '../../components/ui';
import { WaveformChart } from '../../components/WaveformChart';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'LiveTelemetry'>;

interface Vitals {
  hr_bpm?: number;
  spo2?: number;
  temp_c?: number;
}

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
      <Card tone={status === 'open' ? 'accent' : 'flat'}>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <AppText variant="h3">WebSocket subscriber</AppText>
          <Badge label={status} tone={status === 'open' ? 'success' : status === 'error' ? 'danger' : 'default'} dot />
        </View>
        <View style={{ marginTop: spacing.sm }}>
          <KeyValue label="Publishers online" value={String(publishers)} />
          <KeyValue label="Subscribers" value={String(subscribers)} />
          <KeyValue label="Frames received" value={String(frames)} />
        </View>
        {error ? (
          <AppText variant="small" color={colors.danger} style={{ marginTop: 4 }}>
            {error}
          </AppText>
        ) : null}
        {status !== 'open' ? (
          <Button label="Reconnect" variant="secondary" size="sm" onPress={() => setAttempt((value) => value + 1)} style={{ marginTop: spacing.md }} />
        ) : null}
      </Card>

      <Card>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}>
          <LiveVital label="HR" value={vitals.hr_bpm} unit="bpm" />
          <LiveVital label="SpO2" value={vitals.spo2} unit="%" />
          <LiveVital label="Temp" value={vitals.temp_c} unit="C" />
        </View>
      </Card>

      <SectionHeader title="Lead-I ECG" subtitle="Live relayed frames" />
      <Card>
        <WaveformChart x={x} y={ecg} height={150} color={colors.success} />
      </Card>

      <SectionHeader title="PPG" subtitle="Optical pulse waveform" />
      <Card>
        <WaveformChart x={x} y={ppg} height={150} color={colors.violet} />
      </Card>

      <Card tone="flat">
        <AppText variant="small" color={colors.muted} style={{ lineHeight: 19 }}>
          The patient’s app publishes display-rate batches over WSS. Frames are relayed, not stored here. Start the
          publisher from the patient wearable screen once BLE capture is enabled.
        </AppText>
      </Card>
    </Screen>
  );
}

function LiveVital({ label, value, unit }: { label: string; value?: number; unit: string }) {
  return (
    <View style={{ flex: 1 }}>
      <AppText variant="tiny" color={colors.muted}>
        {label}
      </AppText>
      <AppText variant="h2" color={colors.primaryDark}>
        {value !== undefined ? Math.round(value) : '--'}
      </AppText>
      <AppText variant="tiny" color={colors.muted}>
        {unit}
      </AppText>
    </View>
  );
}
