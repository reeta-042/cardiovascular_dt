import { WS_BASE_URL } from '../config';
import { getAccessToken } from '../api/session';
import { useBleStore } from './bleStore';

const FLUSH_MS = 250;
const HEARTBEAT_MS = 20000;
const RECONNECT_MS = 4000;
const MAX_BUFFER = 500;

/**
 * Streams the current live signal to the care team's monitor while the patient
 * has live view open. Samples are relayed for display only; they are not stored
 * by the live monitor. If the link drops, BLE recording continues and the
 * publisher retries in the background until live view stops.
 */
class TelemetryPublisher {
  private socket: WebSocket | null = null;
  private patientId: string | null = null;
  private shouldRun = false;
  private ecg: number[] = [];
  private ppg: number[] = [];
  private flushTimer: ReturnType<typeof setInterval> | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;

  get active(): boolean {
    return this.shouldRun;
  }

  start(patientId: string) {
    if (this.shouldRun && this.patientId === patientId && this.socket) return;
    this.stop();
    this.patientId = patientId;
    this.shouldRun = true;
    this.connect();
    this.flushTimer = setInterval(() => this.flush(), FLUSH_MS);
  }

  stop() {
    this.shouldRun = false;
    this.patientId = null;
    this.ecg = [];
    this.ppg = [];
    if (this.flushTimer) clearInterval(this.flushTimer);
    if (this.heartbeatTimer) clearInterval(this.heartbeatTimer);
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.flushTimer = null;
    this.heartbeatTimer = null;
    this.reconnectTimer = null;
    const socket = this.socket;
    this.socket = null;
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      try {
        socket.close();
      } catch {
        // The link is already gone.
      }
    }
  }

  push(ecg: Int16Array, ppg: Int16Array) {
    if (!this.shouldRun) return;
    const count = Math.min(ecg.length, ppg.length);
    for (let i = 0; i < count; i += 1) {
      this.ecg.push(ecg[i]);
      this.ppg.push(ppg[i]);
    }
    if (this.ecg.length > MAX_BUFFER) this.ecg = this.ecg.slice(-MAX_BUFFER);
    if (this.ppg.length > MAX_BUFFER) this.ppg = this.ppg.slice(-MAX_BUFFER);
  }

  private connect() {
    if (!this.shouldRun || !this.patientId) return;
    const token = getAccessToken();
    if (!token) {
      this.scheduleReconnect();
      return;
    }
    const url =
      WS_BASE_URL +
      '/ws/telemetry/' +
      encodeURIComponent(this.patientId) +
      '?token=' +
      encodeURIComponent(token) +
      '&role=publisher';
    let socket: WebSocket;
    try {
      socket = new WebSocket(url);
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.socket = socket;
    socket.onopen = () => {
      if (this.heartbeatTimer) clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = setInterval(() => {
        if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'ping' }));
      }, HEARTBEAT_MS);
    };
    socket.onerror = () => {
      if (this.socket === socket) this.socket = null;
    };
    socket.onclose = () => {
      if (this.heartbeatTimer) clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
      if (this.socket === socket) this.socket = null;
      if (this.shouldRun) this.scheduleReconnect();
    };
  }

  private flush() {
    if (!this.shouldRun) return;
    const socket = this.socket;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      this.ecg = [];
      this.ppg = [];
      return;
    }
    if (!this.ecg.length && !this.ppg.length) return;
    const ecg = this.ecg.splice(0, this.ecg.length);
    const ppg = this.ppg.splice(0, this.ppg.length);
    const heartRate = useBleStore.getState().liveHeartRate;
    const frame: Record<string, unknown> = { type: 'telemetry', ecg, ppg };
    if (heartRate) frame.vitals = { hr_bpm: heartRate };
    try {
      socket.send(JSON.stringify(frame));
    } catch {
      // The next reconnect will resume the stream.
    }
  }

  private scheduleReconnect() {
    if (!this.shouldRun || this.reconnectTimer) return;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, RECONNECT_MS);
  }
}

export const telemetryPublisher = new TelemetryPublisher();
