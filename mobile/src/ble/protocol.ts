import { Buffer } from 'buffer';
import {
  BINARY_PACKET_BUFFER_SIZE,
  BINARY_PACKET_ECG_DIVISOR,
  BINARY_PACKET_FLAG_CREDIBLE,
  BINARY_PACKET_HEADER_BYTES,
  BINARY_PACKET_LITTLE_ENDIAN,
  BINARY_PACKET_MAGIC,
  BINARY_PACKET_PPG_DIVISOR,
  BINARY_PACKET_TOTAL_BYTES,
  BINARY_PACKET_VERSION,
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
export interface ParsedBinaryPacket {
  magic: number;
  version: number;
  flag: number;
  credible: boolean;
  packetNumber: number;
  ecg: Int16Array;
  ppg: Int16Array;
  heartRate: number;
  spo2: number;
}

function clampInt16(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(-32768, Math.min(32767, Math.round(value)));
}

export function encodeTextCommand(command: string): Uint8Array {
  return Uint8Array.from(Buffer.from(command, 'utf8'));
}

/** Decodes one 212-byte packed BinaryPacket from the wearable stream. */
export function decodeBinaryPacket(bytes: Uint8Array): ParsedBinaryPacket | null {
  if (bytes.length < BINARY_PACKET_TOTAL_BYTES) return null;
  const le = BINARY_PACKET_LITTLE_ENDIAN;
  const view = new DataView(bytes.buffer, bytes.byteOffset, BINARY_PACKET_TOTAL_BYTES);
  const magic = view.getUint16(0, le);
  if (BINARY_PACKET_MAGIC !== null && magic !== BINARY_PACKET_MAGIC) return null;
  const version = view.getUint8(2);
  if (BINARY_PACKET_VERSION !== null && version !== BINARY_PACKET_VERSION) return null;

  const flag = view.getUint8(3);
  const packetNumber = view.getUint32(4, le);

  const ecg = new Int16Array(BINARY_PACKET_BUFFER_SIZE);
  const ppg = new Int16Array(BINARY_PACKET_BUFFER_SIZE);
  const ecgOffset = BINARY_PACKET_HEADER_BYTES;
  const ppgOffset = ecgOffset + BINARY_PACKET_BUFFER_SIZE * 4;

  for (let i = 0; i < BINARY_PACKET_BUFFER_SIZE; i += 1) {
    const rawEcg = view.getInt32(ecgOffset + i * 4, le);
    const rawPpg = view.getUint32(ppgOffset + i * 4, le);
    ecg[i] = clampInt16(rawEcg / BINARY_PACKET_ECG_DIVISOR);
    ppg[i] = clampInt16(rawPpg / BINARY_PACKET_PPG_DIVISOR);
  }

  const trailerOffset = ppgOffset + BINARY_PACKET_BUFFER_SIZE * 4;
  const heartRate = view.getInt16(trailerOffset, le);
  const spo2 = view.getInt16(trailerOffset + 2, le);

  return {
    magic,
    version,
    flag,
    credible: flag === BINARY_PACKET_FLAG_CREDIBLE,
    packetNumber,
    ecg,
    ppg,
    heartRate,
    spo2,
  };
}

/** Reassembles 212-byte BinaryPacket notifications, tolerating split chunks. */
export class BinaryPacketParser {
  private buffer: Uint8Array = new Uint8Array(0);

  push(chunk: Uint8Array): ParsedBinaryPacket[] {
    if (!chunk.length) return [];
    const merged = new Uint8Array(this.buffer.length + chunk.length);
    merged.set(this.buffer, 0);
    merged.set(chunk, this.buffer.length);
    this.buffer = merged;

    const packets: ParsedBinaryPacket[] = [];
    while (this.buffer.length >= BINARY_PACKET_TOTAL_BYTES) {
      if (BINARY_PACKET_MAGIC !== null) {
        const magicIdx = this.findMagic();
        if (magicIdx < 0) {
          this.buffer = this.buffer.subarray(Math.max(0, this.buffer.length - 1));
          break;
        }
        if (magicIdx > 0) this.buffer = this.buffer.subarray(magicIdx);
        if (this.buffer.length < BINARY_PACKET_TOTAL_BYTES) break;
      }

      const decoded = decodeBinaryPacket(this.buffer.subarray(0, BINARY_PACKET_TOTAL_BYTES));
      if (decoded) {
        packets.push(decoded);
        this.buffer = this.buffer.subarray(BINARY_PACKET_TOTAL_BYTES);
      } else {
        this.buffer = this.buffer.subarray(1);
      }
    }

    if (this.buffer.length > 64 * 1024) {
      this.buffer = new Uint8Array(0);
    }
    return packets;
  }

  reset() {
    this.buffer = new Uint8Array(0);
  }

  private findMagic(): number {
    if (BINARY_PACKET_MAGIC === null) return 0;
    const view = new DataView(this.buffer.buffer, this.buffer.byteOffset, this.buffer.byteLength);
    for (let i = 0; i <= this.buffer.length - 2; i += 1) {
      if (view.getUint16(i, BINARY_PACKET_LITTLE_ENDIAN) === BINARY_PACKET_MAGIC) return i;
    }
    return -1;
  }
}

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
