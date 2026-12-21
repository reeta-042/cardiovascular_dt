import { AppState, Platform } from 'react-native';
import { BleManager, ScanMode, State, type Device, type Subscription } from 'react-native-ble-plx';
import { Buffer } from 'buffer';
import { ApiError } from '../api/client';
import { getUploadReport, type UploadReportResult } from '../api/sensor';
import { useAuthStore } from '../store/authStore';
import {
  BINARY_CMD_START,
  BINARY_CMD_STOP,
  BLE_CONNECT_TIMEOUT_MS,
  BLE_CONTROL_UUID,
  BLE_MTU,
  BLE_NAME_PREFIX,
  BLE_SCAN_TIMEOUT_MS,
  BLE_SERVICE_UUID,
  BLE_STREAM_UUID,
  CAPTURE_SECONDS,
  CAPTURE_TARGET_SAMPLES,
  Command,
  DEFAULT_SAMPLE_RATE_HZ,
  LIVE_WINDOW_SAMPLES,
} from './constants';
import {
  decodeCaptureSamples,
  encodeCapture,
  readCaptureHeader,
  reidentifyCapture,
  uuidFromText,
} from './ctb1';
import {
  BinaryPacketParser,
  CaptureAssembler,
  FrameParser,
  decodeStatus,
  encodeCommand,
  encodeTextCommand,
  type WearableStatus,
} from './protocol';
import {
  enqueueCapture,
  listQueue,
  syncQueuedCaptures,
  uploadQueuedCapture,
  type QueuedCapture,
} from './offlineQueue';
import { ensureBlePermissions } from './permissions';
import { telemetryPublisher } from './telemetryPublisher';
import {
  resetBleState,
  useBleStore,
  type BluetoothStatus,
  type NearbyWearable,
} from './bleStore';

const toBase64 = (bytes: Uint8Array): string => Buffer.from(bytes).toString('base64');
const fromBase64 = (value: string): Uint8Array => Uint8Array.from(Buffer.from(value, 'base64'));

function toBluetoothStatus(state: State): BluetoothStatus {
  switch (state) {
    case State.PoweredOn:
      return 'on';
    case State.PoweredOff:
      return 'off';
    case State.Unauthorized:
      return 'unauthorized';
    case State.Unsupported:
      return 'unsupported';
    case State.Resetting:
      return 'resetting';
    default:
      return 'unknown';
  }
}

function friendlyBleError(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  if (/cancel/i.test(message)) return 'The Bluetooth operation was cancelled.';
  if (/permission|authori/i.test(message)) return 'Bluetooth permission is needed. Enable it in Settings.';
  if (/powered off|bluetooth.*off/i.test(message)) return 'Bluetooth is off. Turn it on and try again.';
  if (/timeout|timed out/i.test(message)) return 'The wearable did not respond. Keep it close and try again.';
  if (/not found|not connected/i.test(message)) return 'The wearable is no longer connected. Try reconnecting.';
  return message || 'Bluetooth could not complete that action.';
}

class BleController {
  private manager: BleManager | null = null;
  private device: Device | null = null;
  private initialized = false;
  private scanTimer: ReturnType<typeof setTimeout> | null = null;
  private stateSubscription: Subscription | null = null;
  private streamSubscription: Subscription | null = null;
  private statusSubscription: Subscription | null = null;
  private disconnectSubscription: Subscription | null = null;
  private liveTimer: ReturnType<typeof setInterval> | null = null;
  private captureTimer: ReturnType<typeof setInterval> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private appStateSubscription: { remove(): void } | null = null;

  private parser = new FrameParser();
  private binaryParser = new BinaryPacketParser();
  private assembler = new CaptureAssembler();
  private liveEcg: number[] = [];
  private livePpg: number[] = [];
  private liveDirty = false;
  private lastHeartRateAt = 0;
  private captureEcg: number[] = [];
  private capturePpg: number[] = [];
  private captureStartUs = 0;
  private captureStartedAt = 0;
  private capturePatientId = '';
  private captureDeviceId = '';
  private startedStreamForCapture = false;
  private finishingCapture = false;
  private shouldReconnect = false;
  private reconnectAttempts = 0;
  private lastDeviceId: string | null = null;
  private activeServiceUuid = BLE_SERVICE_UUID;
  private activeStreamUuid = BLE_STREAM_UUID;
  private activeControlUuid = BLE_CONTROL_UUID;
  private lastPacketNumber: number | null = null;
  private droppedPackets = 0;

  get nativeAvailable(): boolean {
    return Platform.OS !== 'web';
  }

  init() {
    if (this.initialized) return;
    this.initialized = true;
    if (!this.nativeAvailable) {
      useBleStore.setState({ bluetooth: 'unsupported' });
      return;
    }
    this.manager = new BleManager();
    this.stateSubscription = this.manager.onStateChange((state) => {
      useBleStore.setState({ bluetooth: toBluetoothStatus(state) });
      if (state === State.PoweredOff) {
        this.stopScan();
        this.handleLinkLoss('Bluetooth was turned off.');
      } else if (state === State.PoweredOn && this.shouldReconnect && !this.device && this.lastDeviceId) {
        this.attemptReconnect();
      }
    }, true);
    this.appStateSubscription = AppState.addEventListener('change', (next) => {
      if (next !== 'active') void this.pauseForBackground();
    });
    void this.refreshQueue();
  }

  async scan(includeAll = false): Promise<void> {
    if (!this.manager) {
      useBleStore.setState({ error: 'Bluetooth capture is available in the iOS and Android app.' });
      return;
    }
    if (useBleStore.getState().scanning || useBleStore.getState().connecting) return;
    const permission = await ensureBlePermissions();
    if (!permission.ok) {
      useBleStore.setState({ error: permission.message || 'Bluetooth permission is needed.' });
      return;
    }
    const ready = await this.waitForPoweredOn();
    if (!ready) return;

    await this.manager.stopDeviceScan().catch(() => undefined);
    useBleStore.setState({ nearby: [], scanning: true, error: null });
    this.parser.reset();
    this.binaryParser.reset();
    this.assembler.reset();

    try {
      await this.manager.startDeviceScan(
        null,
        { allowDuplicates: false, scanMode: ScanMode.LowLatency },
        (error, scanned) => {
          if (error) {
            useBleStore.setState({ scanning: false, error: friendlyBleError(error) });
            this.clearScanTimer();
            return;
          }
          if (!scanned) return;
          const name = scanned.localName || scanned.name || 'Unnamed wearable';
          const advertised = (scanned.serviceUUIDs || []).map((value) => value.toLowerCase());
          const compatible =
            name.toLowerCase().includes(BLE_NAME_PREFIX.toLowerCase()) ||
            advertised.includes(BLE_SERVICE_UUID.toLowerCase());
          if (!includeAll && !compatible) return;
          const entry: NearbyWearable = {
            id: scanned.id,
            name,
            rssi: scanned.rssi ?? null,
            compatible,
            isConnectable: scanned.isConnectable !== false,
          };
          const current = useBleStore.getState().nearby.filter((item) => item.id !== entry.id);
          const next = [entry, ...current]
            .sort((a, b) => Number(b.compatible) - Number(a.compatible) || (b.rssi ?? -127) - (a.rssi ?? -127))
            .slice(0, 30);
          useBleStore.setState({ nearby: next });
        },
      );
      this.clearScanTimer();
      this.scanTimer = setTimeout(() => {
        void this.stopScan();
      }, BLE_SCAN_TIMEOUT_MS);
    } catch (error) {
      useBleStore.setState({ scanning: false, error: friendlyBleError(error) });
    }
  }

  async stopScan(): Promise<void> {
    this.clearScanTimer();
    useBleStore.setState({ scanning: false });
    if (this.manager) await this.manager.stopDeviceScan().catch(() => undefined);
  }

  async connect(deviceId: string, isReconnect = false): Promise<void> {
    if (!this.manager) {
      useBleStore.setState({ error: 'Bluetooth capture is available in the iOS and Android app.' });
      return;
    }
    if (useBleStore.getState().connecting) return;
    await this.stopScan();
    this.lastDeviceId = deviceId;
    this.shouldReconnect = true;
    useBleStore.setState({ connecting: true, error: null });
    try {
      const device = await this.manager.connectToDevice(deviceId, {
        timeout: BLE_CONNECT_TIMEOUT_MS,
        requestMTU: BLE_MTU,
      });
      if (Platform.OS === 'android') {
        await device.requestMTU(BLE_MTU).catch(() => undefined);
      }
      this.device = device;
      await device.discoverAllServicesAndCharacteristics();
      await this.resolveGattCharacteristics(device);
      this.reconnectAttempts = 0;
      this.attachDevice(device);
      useBleStore.setState({ connecting: false, error: null });
      void this.refreshQueue();
    } catch (error) {
      const message = friendlyBleError(error);
      const failed = this.device;
      this.device = null;
      if (failed) await failed.cancelConnection().catch(() => undefined);
      useBleStore.setState({ connecting: false, error: message });
      if (!isReconnect) {
        this.shouldReconnect = false;
        this.lastDeviceId = null;
      } else if (this.shouldReconnect && this.reconnectAttempts < 3) {
        this.scheduleReconnect();
      }
    }
  }

  async disconnect(): Promise<void> {
    telemetryPublisher.stop();
    this.shouldReconnect = false;
    this.lastDeviceId = null;
    this.clearReconnectTimer();
    await this.cancelCapture();
    this.stopLiveFlush();
    this.detachSubscriptions();
    const device = this.device;
    this.device = null;
    resetBleState();
    useBleStore.setState({ bluetooth: useBleStore.getState().bluetooth });
    if (device) await device.cancelConnection().catch(() => undefined);
  }

  async startLive(patientId: string): Promise<void> {
    if (!this.device) {
      useBleStore.setState({ error: 'Connect a wearable first.' });
      return;
    }
    if (useBleStore.getState().streaming) return;
    await this.sendCommand(Command.START_SAMPLES);
    useBleStore.setState({ streaming: true, error: null });
    telemetryPublisher.start(patientId);
  }

  async stopLive(): Promise<void> {
    if (useBleStore.getState().capture.active) return;
    telemetryPublisher.stop();
    await this.sendCommand(Command.STOP);
    useBleStore.setState({ streaming: false });
  }

  async startCapture(patientId: string, deviceId: string): Promise<void> {
    if (!this.device) {
      useBleStore.setState({ error: 'Connect your wearable before capturing.' });
      return;
    }
    if (useBleStore.getState().capture.active) return;
    try {
      uuidFromText(patientId, 'Patient id');
      uuidFromText(deviceId, 'Device id');
    } catch (error) {
      useBleStore.setState({ error: error instanceof Error ? error.message : 'Device details are incomplete.' });
      return;
    }
    this.capturePatientId = patientId;
    this.captureDeviceId = deviceId;
    this.captureEcg = [];
    this.capturePpg = [];
    this.finishingCapture = false;
    this.captureStartedAt = Date.now();
    this.captureStartUs = this.captureStartedAt * 1000;
    this.assembler.reset();
    this.parser.reset();
    this.binaryParser.reset();
    this.lastPacketNumber = null;
    this.droppedPackets = 0;
    this.startedStreamForCapture = !useBleStore.getState().streaming;
    useBleStore.setState({
      error: null,
      capture: { active: true, seconds: 0, samples: 0, progress: 0, error: null },
    });
    this.startLiveFlush();
    if (this.startedStreamForCapture) {
      await this.sendCommand(Command.START_SAMPLES);
      useBleStore.setState({ streaming: true });
    }
    this.captureTimer = setInterval(() => this.tickCapture(), 250);
  }

  async cancelCapture(reason?: string): Promise<void> {
    const wasActive = useBleStore.getState().capture.active;
    this.clearCaptureTimer();
    const startedStream = this.startedStreamForCapture;
    this.startedStreamForCapture = false;
    this.captureEcg = [];
    this.capturePpg = [];
    useBleStore.setState((state) => ({
      capture: {
        ...state.capture,
        active: false,
        progress: wasActive ? 0 : state.capture.progress,
        error: reason || null,
      },
    }));
    if (wasActive && startedStream) {
      await this.sendCommand(Command.STOP);
      useBleStore.setState({ streaming: false });
    }
    if (reason) useBleStore.setState({ error: reason });
  }

  async syncQueue(): Promise<void> {
    if (useBleStore.getState().syncing) return;
    useBleStore.setState({ syncing: true, syncMessage: null });
    try {
      const outcome = await syncQueuedCaptures(useAuthStore.getState().patientId || undefined);
      const accepted = outcome.details?.results.filter((item) => item.status === 'accepted' && item.upload?.upload_id) || [];
      const latestUpload = accepted[accepted.length - 1]?.upload;
      if (latestUpload?.upload_id) {
        const report = await this.pollUploadReport(latestUpload.upload_id);
        useBleStore.setState({
          lastUpload: {
            status: 'uploaded',
            message: outcome.message,
            uploadId: latestUpload.upload_id,
            quality: typeof report?.quality === 'number' ? report.quality : typeof latestUpload.quality === 'number' ? latestUpload.quality : null,
            mode: report?.mode ?? null,
            historical: report?.historical ?? false,
            pressures: report?.pressures ?? null,
            hrBpm: typeof report?.hr_bpm === 'number' ? report.hr_bpm : null,
            notice: report?.notice ?? null,
          },
        });
      }
      useBleStore.setState({ syncMessage: outcome.message, error: outcome.failed ? outcome.message : null });
    } catch (error) {
      useBleStore.setState({ error: error instanceof Error ? error.message : 'Sync failed.' });
    } finally {
      useBleStore.setState({ syncing: false });
      await this.refreshQueue();
    }
  }

  async refreshQueue(): Promise<void> {
    const patientId = useAuthStore.getState().patientId;
    if (!patientId) {
      useBleStore.setState({ queuePending: 0, queueFailed: 0 });
      return;
    }
    try {
      const queue = await listQueue(patientId);
      useBleStore.setState({ queuePending: queue.pending, queueFailed: queue.failed });
    } catch {
      // The queue is best-effort; the next capture will retry.
    }
  }

  private async pauseForBackground() {
    if (useBleStore.getState().capture.active) {
      await this.cancelCapture('Capture stopped because the app moved to the background.');
    }
    if (useBleStore.getState().streaming) {
      telemetryPublisher.stop();
      await this.sendCommand(Command.STOP);
      useBleStore.setState({ streaming: false });
    }
  }

  private async waitForPoweredOn(): Promise<boolean> {
    if (!this.manager) return false;
    const current = await this.manager.state().catch(() => State.Unknown);
    if (current === State.PoweredOn) {
      useBleStore.setState({ bluetooth: 'on' });
      return true;
    }
    if (current === State.Unsupported) {
      useBleStore.setState({ bluetooth: 'unsupported', error: 'This device does not support Bluetooth Low Energy.' });
      return false;
    }
    if (current === State.Unauthorized) {
      useBleStore.setState({ bluetooth: 'unauthorized', error: 'Bluetooth permission is needed. Enable it in Settings.' });
      return false;
    }
    if (current === State.PoweredOff) {
      useBleStore.setState({ bluetooth: 'off' });
    }
    return new Promise<boolean>((resolve) => {
      let settled = false;
      const finish = (value: boolean) => {
        if (settled) return;
        settled = true;
        subscription.remove();
        resolve(value);
      };
      const subscription = this.manager!.onStateChange((state) => {
        useBleStore.setState({ bluetooth: toBluetoothStatus(state) });
        if (state === State.PoweredOn) finish(true);
        else if (state === State.Unsupported || state === State.Unauthorized) finish(false);
      });
      setTimeout(() => {
        if (!settled) {
          useBleStore.setState({ error: 'Turn on Bluetooth, then try again.' });
          finish(false);
        }
      }, 6000);
    });
  }

  private async resolveGattCharacteristics(device: Device) {
    this.activeServiceUuid = BLE_SERVICE_UUID;
    this.activeStreamUuid = BLE_STREAM_UUID;
    this.activeControlUuid = BLE_CONTROL_UUID;
    try {
      const services = await device.services();
      const standardPrefixes = ['00001800', '00001801', '0000180a', '0000180f'];
      const ordered = [...services].sort((a, b) => {
        const aMatch = a.uuid.toLowerCase() === BLE_SERVICE_UUID.toLowerCase() ? 0 : 1;
        const bMatch = b.uuid.toLowerCase() === BLE_SERVICE_UUID.toLowerCase() ? 0 : 1;
        return aMatch - bMatch;
      });
      for (const service of ordered) {
        const lower = service.uuid.toLowerCase();
        if (standardPrefixes.some((prefix) => lower.startsWith(prefix))) continue;
        const chars = await service.characteristics();
        const stream =
          chars.find((c) => c.uuid.toLowerCase() === BLE_STREAM_UUID.toLowerCase()) ||
          chars.find((c) => c.isNotifiable);
        const control =
          chars.find((c) => c.uuid.toLowerCase() === BLE_CONTROL_UUID.toLowerCase()) ||
          chars.find((c) => c.isWritableWithResponse || c.isWritableWithoutResponse);
        if (stream && control) {
          this.activeServiceUuid = service.uuid;
          this.activeStreamUuid = stream.uuid;
          this.activeControlUuid = control.uuid;
          return;
        }
      }
    } catch {
      // Fall back to default UUIDs if dynamic discovery fails.
    }
  }

  private attachDevice(device: Device) {
    this.detachSubscriptions();
    const name = device.localName || device.name || 'CardioSynX wearable';
    const info = {
      id: device.id,
      name,
      rssi: device.rssi ?? null,
      battery: null as number | null,
      firmware: null as string | null,
      serial: null as string | null,
      deviceUuid: null as string | null,
      sampleRateHz: DEFAULT_SAMPLE_RATE_HZ,
      mode: null as string | null,
    };
    useBleStore.setState({ connected: info, error: null, liveRateHz: DEFAULT_SAMPLE_RATE_HZ });
    this.parser.reset();
    this.binaryParser.reset();
    this.assembler.reset();
    this.lastPacketNumber = null;
    this.droppedPackets = 0;
    this.streamSubscription = device.monitorCharacteristicForService(
      this.activeServiceUuid,
      this.activeStreamUuid,
      (error, characteristic) => {
        if (error) return;
        if (!characteristic?.value) return;
        try {
          this.onNotification(fromBase64(characteristic.value));
        } catch {
          useBleStore.setState({ error: 'A Bluetooth data frame could not be read.' });
        }
      },
    );
    this.disconnectSubscription = device.onDisconnected(() => {
      this.handleLinkLoss('The wearable disconnected.');
    });
    this.startLiveFlush();
  }

  private detachSubscriptions() {
    this.streamSubscription?.remove();
    this.statusSubscription?.remove();
    this.disconnectSubscription?.remove();
    this.streamSubscription = null;
    this.statusSubscription = null;
    this.disconnectSubscription = null;
  }

  private applyStatus(status: WearableStatus) {
    if (status.sampleRateHz && status.sampleRateHz > 0 && status.sampleRateHz <= 4000) {
      useBleStore.setState({ liveRateHz: status.sampleRateHz });
    }
    if (status.message) useBleStore.setState({ error: status.message });
    useBleStore.setState((state) => ({
      connected: state.connected
        ? {
            ...state.connected,
            battery: status.battery ?? state.connected.battery,
            firmware: status.firmware ?? state.connected.firmware,
            serial: status.serial ?? state.connected.serial,
            deviceUuid: status.deviceId ?? state.connected.deviceUuid,
            sampleRateHz: status.sampleRateHz ?? state.connected.sampleRateHz,
            mode: status.mode ?? state.connected.mode,
          }
        : state.connected,
      streaming: status.streaming ?? state.streaming,
    }));
  }

  private onNotification(bytes: Uint8Array) {
    const packets = this.binaryParser.push(bytes);
    for (const packet of packets) {
      if (this.lastPacketNumber !== null && packet.packetNumber > this.lastPacketNumber + 1) {
        this.droppedPackets += packet.packetNumber - this.lastPacketNumber - 1;
      }
      this.lastPacketNumber = packet.packetNumber;

      if (!packet.credible) {
        // Discard non-credible packets (e.g. lead-off or interruption);
        // capture continues until CAPTURE_TARGET_SAMPLES credible samples arrive.
        continue;
      }
      if (packet.heartRate > 0 && packet.heartRate <= 250) {
        useBleStore.setState({ liveHeartRate: packet.heartRate });
      }
      if (packet.ecg.length) this.onSamples(packet.ecg, packet.ppg);
    }
  }

  private onSamples(ecg: Int16Array, ppg: Int16Array) {
    const count = Math.min(ecg.length, ppg.length);
    telemetryPublisher.push(ecg, ppg);
    const capturing = useBleStore.getState().capture.active;
    for (let i = 0; i < count; i += 1) {
      if (capturing) {
        this.captureEcg.push(ecg[i]);
        this.capturePpg.push(ppg[i]);
      }
      this.liveEcg.push(ecg[i]);
      this.livePpg.push(ppg[i]);
    }
    if (this.liveEcg.length > LIVE_WINDOW_SAMPLES) {
      this.liveEcg = this.liveEcg.slice(-LIVE_WINDOW_SAMPLES);
      this.livePpg = this.livePpg.slice(-LIVE_WINDOW_SAMPLES);
    }
    this.liveDirty = true;
    const capture = useBleStore.getState().capture;
    if (capture.active) {
      useBleStore.setState({
        capture: {
          ...capture,
          samples: this.captureEcg.length,
        },
      });
    }
    this.updateHeartRate();
  }

  private onPacket(packet: Uint8Array) {
    let header;
    try {
      header = readCaptureHeader(packet);
    } catch {
      return;
    }
    try {
      const samples = decodeCaptureSamples(packet);
      const ecg = Int16Array.from(samples.ecg, (value) => Math.max(-32768, Math.min(32767, Math.round(value))));
      const ppg = Int16Array.from(samples.ppg, (value) => Math.max(-32768, Math.min(32767, Math.round(value))));
      this.onSamples(ecg, ppg);
    } catch {
      // Verification already happened; display is best-effort.
    }
    const state = useBleStore.getState();
    if (!state.capture.active || this.finishingCapture) return;
    this.finishingCapture = true;
    try {
      const reassigned = reidentifyCapture(packet, this.capturePatientId, this.captureDeviceId);
      void this.completePacketCapture(reassigned, header.sampleRateHz);
    } catch (error) {
      useBleStore.setState({
        capture: {
          ...state.capture,
          active: false,
          error: error instanceof Error ? error.message : 'The capture could not be prepared.',
        },
      });
    }
  }

  private tickCapture() {
    const state = useBleStore.getState();
    if (!state.capture.active) {
      this.clearCaptureTimer();
      return;
    }
    const rate = state.connected?.sampleRateHz || state.liveRateHz || DEFAULT_SAMPLE_RATE_HZ;
    const targetSamples = CAPTURE_TARGET_SAMPLES;
    const collected = Math.min(this.captureEcg.length, this.capturePpg.length);
    const progress = Math.max(0, Math.min(1, collected / targetSamples));
    useBleStore.setState({
      capture: {
        ...state.capture,
        active: true,
        seconds: Math.min(CAPTURE_SECONDS, Math.floor(collected / rate)),
        samples: collected,
        progress,
        error: null,
      },
    });
    if (collected >= targetSamples) {
      void this.completeSampleCapture(rate);
    }
  }

  private failCapture(message: string) {
    useBleStore.setState((state) => ({
      capture: { ...state.capture, active: false, progress: 0, error: message },
    }));
    void this.stopStreamIfStarted();
  }

  private async stopStreamIfStarted() {
    if (!this.startedStreamForCapture) return;
    this.startedStreamForCapture = false;
    await this.sendCommand(Command.STOP);
    useBleStore.setState({ streaming: false });
  }

  private async completeSampleCapture(rate: number) {
    const state = useBleStore.getState();
    if (!state.capture.active || this.finishingCapture) return;
    this.finishingCapture = true;
    this.clearCaptureTimer();
    const wanted = Math.min(CAPTURE_TARGET_SAMPLES, this.captureEcg.length, this.capturePpg.length);
    if (wanted < CAPTURE_TARGET_SAMPLES) {
      this.failCapture('Not enough credible samples arrived. Keep the wearable in place and try again.');
      return;
    }
    const ecg = this.captureEcg.slice(0, wanted);
    const ppg = this.capturePpg.slice(0, wanted);
    useBleStore.setState({
      capture: { active: false, seconds: CAPTURE_SECONDS, samples: wanted, progress: 1, error: null },
    });
    await this.stopStreamIfStarted();
    try {
      const encoded = encodeCapture({
        ecg,
        ppg,
        patientId: this.capturePatientId,
        deviceId: this.captureDeviceId,
        captureStartUs: this.captureStartUs,
        sampleRateHz: rate,
        requestRawRetention: true,
      });
      await this.deliverEncodedCapture(encoded.bytes, encoded.packetId, encoded.captureStartUs, encoded.sampleRateHz, encoded.ecgCount, encoded.ppgCount);
    } catch (error) {
      useBleStore.setState((current) => ({
        capture: {
          ...current.capture,
          active: false,
          error: error instanceof Error ? error.message : 'The capture could not be saved.',
        },
      }));
    }
  }

  private async completePacketCapture(packet: Uint8Array, rate: number) {
    this.finishingCapture = true;
    this.clearCaptureTimer();
    const header = readCaptureHeader(packet);
    useBleStore.setState({
      capture: { active: false, seconds: CAPTURE_SECONDS, samples: header.ecgCount, progress: 1, error: null },
    });
    await this.stopStreamIfStarted();
    try {
      await this.deliverEncodedCapture(
        packet,
        header.packetId,
        header.captureStartUs,
        header.sampleRateHz || rate,
        header.ecgCount,
        header.ppgCount,
      );
    } catch (error) {
      useBleStore.setState((current) => ({
        capture: {
          ...current.capture,
          active: false,
          error: error instanceof Error ? error.message : 'The capture could not be saved.',
        },
      }));
    }
  }

  private async deliverEncodedCapture(
    bytes: Uint8Array,
    packetId: string,
    captureStartUs: number,
    sampleRateHz: number,
    ecgCount: number,
    ppgCount: number,
  ) {
    const entry = await enqueueCapture({
      bytes,
      packetId,
      patientId: this.capturePatientId,
      deviceId: this.captureDeviceId,
      captureStartUs,
      sampleRateHz,
      ecgCount,
      ppgCount,
    });
    await this.refreshQueue();
    useBleStore.setState({ lastUpload: { status: 'queued', message: 'Saved on this phone.' } });
    await this.uploadQueued(entry);
  }

  private async pollUploadReport(uploadId: string): Promise<UploadReportResult | null> {
    for (let attempt = 0; attempt < 4; attempt += 1) {
      try {
        const report = await getUploadReport(uploadId);
        if (report.status === 'ready') return report;
      } catch (error) {
        if (error instanceof ApiError && error.status === 422) {
          return {
            upload_id: uploadId,
            patient_id: '',
            status: 'ready',
            pressures: null,
            hr_bpm: null,
            notice: error.message || 'Poor signal quality. Please repeat the recording.',
          };
        }
        return null;
      }
      await new Promise((resolve) => setTimeout(resolve, 1200));
    }
    return null;
  }

  private async uploadQueued(entry: QueuedCapture) {
    try {
      const result = await uploadQueuedCapture(entry, entry.attempts > 0);
      const report = result.upload_id ? await this.pollUploadReport(result.upload_id) : null;
      useBleStore.setState({
        lastUpload: {
          status: 'uploaded',
          message: result.duplicate ? 'This capture was already on the server.' : 'Capture uploaded and sent for analysis.',
          uploadId: result.upload_id,
          quality: typeof report?.quality === 'number' ? report.quality : typeof result.quality === 'number' ? result.quality : null,
          mode: report?.mode ?? null,
          historical: report?.historical ?? false,
          pressures: report?.pressures ?? null,
          hrBpm: typeof report?.hr_bpm === 'number' ? report.hr_bpm : null,
          notice: report?.notice ?? null,
        },
      });
    } catch (error) {
      const rejected = error instanceof ApiError && error.status >= 400 && error.status < 500;
      useBleStore.setState({
        lastUpload: rejected
          ? {
              status: 'failed',
              message: 'Saved on this phone, but the server did not accept it: ' + error.message,
            }
          : {
              status: 'queued',
              message: 'Saved on this phone. It will upload when the connection is back.',
            },
        error: rejected ? error.message : null,
      });
    } finally {
      await this.refreshQueue();
    }
  }

  private async sendCommand(command: number, argument?: Uint8Array) {
    if (!this.device) return;
    let payload: Uint8Array;
    if (command === Command.START_SAMPLES) {
      payload = encodeTextCommand(BINARY_CMD_START);
    } else if (command === Command.STOP) {
      payload = encodeTextCommand(BINARY_CMD_STOP);
    } else {
      payload = encodeCommand(command, argument);
    }
    const value = toBase64(payload);
    try {
      await this.device.writeCharacteristicWithResponseForService(
        this.activeServiceUuid,
        this.activeControlUuid,
        value,
      );
    } catch {
      try {
        await this.device.writeCharacteristicWithoutResponseForService(
          this.activeServiceUuid,
          this.activeControlUuid,
          value,
        );
      } catch (error) {
        useBleStore.setState({ error: friendlyBleError(error) });
      }
    }
  }

  private startLiveFlush() {
    if (this.liveTimer) return;
    this.liveTimer = setInterval(() => {
      if (!this.liveDirty) return;
      this.liveDirty = false;
      useBleStore.setState({ liveEcg: this.liveEcg.slice(), livePpg: this.livePpg.slice() });
    }, 120);
  }

  private stopLiveFlush() {
    if (this.liveTimer) clearInterval(this.liveTimer);
    this.liveTimer = null;
    this.liveEcg = [];
    this.livePpg = [];
    this.liveDirty = false;
    useBleStore.setState({ liveEcg: [], livePpg: [], liveHeartRate: null });
  }

  private updateHeartRate() {
    const now = Date.now();
    if (now - this.lastHeartRateAt < 1000) return;
    this.lastHeartRateAt = now;
    const rate = useBleStore.getState().connected?.sampleRateHz || useBleStore.getState().liveRateHz || DEFAULT_SAMPLE_RATE_HZ;
    const signal = this.liveEcg;
    if (signal.length < rate * 2) {
      useBleStore.setState({ liveHeartRate: null });
      return;
    }
    let mean = 0;
    for (const value of signal) mean += value;
    mean /= signal.length;
    let variance = 0;
    for (const value of signal) variance += (value - mean) ** 2;
    const threshold = Math.sqrt(variance / signal.length) * 1.1;
    if (!Number.isFinite(threshold) || threshold < 1) {
      useBleStore.setState({ liveHeartRate: null });
      return;
    }
    const peaks: number[] = [];
    let lastPeak = -Infinity;
    for (let i = 1; i < signal.length - 1; i += 1) {
      const value = Math.abs(signal[i] - mean);
      if (value < threshold) continue;
      const previous = Math.abs(signal[i - 1] - mean);
      const next = Math.abs(signal[i + 1] - mean);
      if (value >= previous && value >= next && i - lastPeak > rate * 0.33) {
        peaks.push(i);
        lastPeak = i;
      }
    }
    if (peaks.length < 2) {
      useBleStore.setState({ liveHeartRate: null });
      return;
    }
    let total = 0;
    for (let i = 1; i < peaks.length; i += 1) total += peaks[i] - peaks[i - 1];
    const averageInterval = total / (peaks.length - 1);
    const estimate = averageInterval > 0 ? (60 * rate) / averageInterval : null;
    useBleStore.setState({
      liveHeartRate: estimate && estimate >= 30 && estimate <= 220 ? Math.round(estimate) : null,
    });
  }

  private handleLinkLoss(message: string) {
    telemetryPublisher.stop();
    this.detachSubscriptions();
    this.device = null;
    this.stopLiveFlush();
    this.clearCaptureTimer();
    this.captureEcg = [];
    this.capturePpg = [];
    const captureActive = useBleStore.getState().capture.active;
    useBleStore.setState((state) => ({
      connected: null,
      streaming: false,
      capture: {
        ...state.capture,
        active: false,
        error: captureActive ? 'Capture stopped because the wearable disconnected.' : state.capture.error,
      },
      error: message,
    }));
    if (this.shouldReconnect && this.lastDeviceId) {
      if (this.reconnectAttempts < 3) this.scheduleReconnect();
      else useBleStore.setState({ error: 'The wearable did not reconnect. Open the scanner to try again.' });
    }
  }

  private scheduleReconnect() {
    this.clearReconnectTimer();
    this.reconnectTimer = setTimeout(() => {
      if (!this.shouldReconnect || !this.lastDeviceId) return;
      this.reconnectAttempts += 1;
      void this.connect(this.lastDeviceId, true);
    }, 2000);
  }

  private attemptReconnect() {
    if (!this.lastDeviceId || this.reconnectAttempts >= 3) return;
    this.reconnectAttempts += 1;
    void this.connect(this.lastDeviceId, true);
  }

  private clearReconnectTimer() {
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.reconnectTimer = null;
  }

  private clearScanTimer() {
    if (this.scanTimer) clearTimeout(this.scanTimer);
    this.scanTimer = null;
  }

  private clearCaptureTimer() {
    if (this.captureTimer) clearInterval(this.captureTimer);
    this.captureTimer = null;
  }

  destroy() {
    telemetryPublisher.stop();
    this.clearScanTimer();
    this.clearReconnectTimer();
    this.clearCaptureTimer();
    this.stopLiveFlush();
    this.detachSubscriptions();
    this.stateSubscription?.remove();
    this.stateSubscription = null;
    this.appStateSubscription?.remove();
    this.appStateSubscription = null;
    if (this.manager) {
      void this.manager.destroy();
      this.manager = null;
    }
    this.device = null;
    this.initialized = false;
  }
}

export const bleController = new BleController();
