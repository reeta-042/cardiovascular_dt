import { create } from 'zustand';

export type BluetoothStatus = 'unknown' | 'unsupported' | 'off' | 'on' | 'unauthorized' | 'resetting';

export interface NearbyWearable {
  id: string;
  name: string;
  rssi: number | null;
  compatible: boolean;
  isConnectable: boolean;
}

export interface ConnectedWearable {
  id: string;
  name: string;
  rssi: number | null;
  battery: number | null;
  firmware: string | null;
  serial: string | null;
  deviceUuid: string | null;
  sampleRateHz: number;
  mode: string | null;
}

export interface CaptureProgress {
  active: boolean;
  seconds: number;
  samples: number;
  progress: number;
  error: string | null;
}

export interface UploadReceipt {
  status: 'uploaded' | 'queued' | 'failed';
  message: string;
  uploadId?: string;
  quality?: number | null;
  mode?: string | null;
  historical?: boolean;
  pressures?: { SBP: number; DBP: number; MAP?: number; PP?: number } | null;
  hrBpm?: number | null;
  notice?: string | null;
}

interface BleState {
  bluetooth: BluetoothStatus;
  scanning: boolean;
  connecting: boolean;
  connected: ConnectedWearable | null;
  streaming: boolean;
  error: string | null;
  nearby: NearbyWearable[];
  liveEcg: number[];
  livePpg: number[];
  liveRateHz: number;
  liveHeartRate: number | null;
  capture: CaptureProgress;
  queuePending: number;
  queueFailed: number;
  syncing: boolean;
  syncMessage: string | null;
  lastUpload: UploadReceipt | null;
}

export const useBleStore = create<BleState>(() => ({
  bluetooth: 'unknown',
  scanning: false,
  connecting: false,
  connected: null,
  streaming: false,
  error: null,
  nearby: [],
  liveEcg: [],
  livePpg: [],
  liveRateHz: 125,
  liveHeartRate: null,
  capture: { active: false, seconds: 0, samples: 0, progress: 0, error: null },
  queuePending: 0,
  queueFailed: 0,
  syncing: false,
  syncMessage: null,
  lastUpload: null,
}));

export function resetBleState() {
  useBleStore.setState({
    bluetooth: useBleStore.getState().bluetooth === 'unsupported' ? 'unsupported' : 'unknown',
    scanning: false,
    connecting: false,
    connected: null,
    streaming: false,
    error: null,
    nearby: [],
    liveEcg: [],
    livePpg: [],
    liveHeartRate: null,
    capture: { active: false, seconds: 0, samples: 0, progress: 0, error: null },
    queuePending: 0,
    queueFailed: 0,
    syncing: false,
    syncMessage: null,
    lastUpload: null,
  });
}
