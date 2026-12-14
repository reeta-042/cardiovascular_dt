import { Buffer } from 'buffer';
import {
  FRAME_HEADER_BYTES,
  FRAME_SYNC_0,
  FRAME_SYNC_1,
  MAX_FRAME_PAYLOAD,
} from './constants';

export interface Frame {
  type: number;
  payload: Uint8Array;
}

export function encodeFrame(type: number, payload: Uint8Array): Uint8Array {
  if (payload.length > MAX_FRAME_PAYLOAD) {
    throw new Error('Frame is too large for a Bluetooth notification.');
  }
  const out = new Uint8Array(FRAME_HEADER_BYTES + payload.length);
  out[0] = FRAME_SYNC_0;
  out[1] = FRAME_SYNC_1;
  out[2] = type;
  out[3] = payload.length;
  out.set(payload, FRAME_HEADER_BYTES);
  return out;
}

export function encodeCommand(command: number, argument?: Uint8Array): Uint8Array {
  const payload = new Uint8Array(1 + (argument ? argument.length : 0));
  payload[0] = command;
  if (argument) payload.set(argument, 1);
  return encodeFrame(0x10, payload);
}

/** Reassembles framed notifications, tolerating split or combined frames. */
export class FrameParser {
  private buffer: Uint8Array = new Uint8Array(0);

  push(chunk: Uint8Array): Frame[] {
    if (!chunk.length) return [];
    const merged = new Uint8Array(this.buffer.length + chunk.length);
    merged.set(this.buffer, 0);
    merged.set(chunk, this.buffer.length);
    this.buffer = merged;
    const frames: Frame[] = [];
    while (this.buffer.length >= FRAME_HEADER_BYTES) {
      if (this.buffer[0] !== FRAME_SYNC_0 || this.buffer[1] !== FRAME_SYNC_1) {
        const next = this.findSync(1);
        if (next < 0) {
          this.buffer = new Uint8Array(0);
          break;
        }
        this.buffer = this.buffer.subarray(next);
        continue;
      }
      const length = this.buffer[3];
      const total = FRAME_HEADER_BYTES + length;
      if (this.buffer.length < total) break;
      frames.push({
        type: this.buffer[2],
        payload: this.buffer.slice(FRAME_HEADER_BYTES, total),
      });
      this.buffer = this.buffer.subarray(total);
    }
    if (this.buffer.length > 64 * 1024) {
      this.buffer = new Uint8Array(0);
    }
    return frames;
  }

  reset() {
    this.buffer = new Uint8Array(0);
  }

  private findSync(from: number): number {
    for (let i = from; i < this.buffer.length - 1; i += 1) {
      if (this.buffer[i] === FRAME_SYNC_0 && this.buffer[i + 1] === FRAME_SYNC_1) return i;
    }
    return -1;
  }
}

export interface SamplePairs {
  ecg: Int16Array;
  ppg: Int16Array;
}

/** A sample frame is a run of little-endian [ECG int16, PPG int16] pairs. */
export function decodeSampleFrame(payload: Uint8Array): SamplePairs {
  const pairs = Math.floor(payload.length / 4);
  const ecg = new Int16Array(pairs);
  const ppg = new Int16Array(pairs);
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  for (let i = 0; i < pairs; i += 1) {
    ecg[i] = view.getInt16(i * 4, true);
    ppg[i] = view.getInt16(i * 4 + 2, true);
  }
  return { ecg, ppg };
}

export interface WearableStatus {
  battery?: number;
  firmware?: string;
  deviceId?: string;
  serial?: string;
  sampleRateHz?: number;
  streaming?: boolean;
  mode?: string;
  message?: string;
}

export function decodeStatus(payload: Uint8Array): WearableStatus {
  const text = Buffer.from(payload).toString('utf8');
  let raw: Record<string, unknown>;
  try {
    raw = JSON.parse(text) as Record<string, unknown>;
  } catch {
    return { message: text.slice(0, 120) };
  }
  const number = (value: unknown) =>
    typeof value === 'number' && Number.isFinite(value) ? value : undefined;
  const string = (value: unknown) => (typeof value === 'string' && value ? value : undefined);
  return {
    battery: number(raw.battery ?? raw.battery_pct),
    firmware: string(raw.firmware ?? raw.fw),
    deviceId: string(raw.device_id ?? raw.deviceId),
    serial: string(raw.serial),
    sampleRateHz: number(raw.sample_rate_hz ?? raw.sampleRateHz),
    streaming: typeof raw.streaming === 'boolean' ? raw.streaming : undefined,
    mode: string(raw.mode),
    message: string(raw.message),
  };
}

/**
 * Reassembles completed binary capture slices. A valid packet declares its
 * payload length in the header, so no separate length prefix is needed.
 */
export class CaptureAssembler {
  private buffer: Uint8Array = new Uint8Array(0);
  private static MAGIC = new Uint8Array([0x43, 0x54, 0x42, 0x31]); // CTB1
  private static HEADER_BYTES = 128;
  private static TRAILER_BYTES = 32;
  private static MAX_BYTES = 8 * 1024 * 1024;

  push(chunk: Uint8Array): Uint8Array[] {
    if (!chunk.length) return [];
    const merged = new Uint8Array(this.buffer.length + chunk.length);
    merged.set(this.buffer, 0);
    merged.set(chunk, this.buffer.length);
    this.buffer = merged;
    const packets: Uint8Array[] = [];
    while (this.buffer.length >= 4) {
      const magic = this.findMagic();
      if (magic < 0) {
        this.buffer = new Uint8Array(0);
        break;
      }
      if (magic > 0) this.buffer = this.buffer.subarray(magic);
      if (this.buffer.length < 116) break;
      const view = new DataView(this.buffer.buffer, this.buffer.byteOffset, this.buffer.byteLength);
      const payloadLength = view.getUint32(112, true);
      const total = CaptureAssembler.HEADER_BYTES + payloadLength + CaptureAssembler.TRAILER_BYTES;
      if (total > CaptureAssembler.MAX_BYTES) {
        this.buffer = this.buffer.subarray(4);
        continue;
      }
      if (this.buffer.length < total) break;
      packets.push(this.buffer.slice(0, total));
      this.buffer = this.buffer.subarray(total);
    }
    if (this.buffer.length > CaptureAssembler.MAX_BYTES) this.buffer = new Uint8Array(0);
    return packets;
  }

  reset() {
    this.buffer = new Uint8Array(0);
  }

  private findMagic(): number {
    const magic = CaptureAssembler.MAGIC;
    for (let i = 0; i <= this.buffer.length - 4; i += 1) {
      if (
        this.buffer[i] === magic[0] &&
        this.buffer[i + 1] === magic[1] &&
        this.buffer[i + 2] === magic[2] &&
        this.buffer[i + 3] === magic[3]
      ) {
        return i;
      }
    }
    return -1;
  }
}
