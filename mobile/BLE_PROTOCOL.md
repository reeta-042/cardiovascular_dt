# CardioSynX wearable radio profile (v1)

This is the Bluetooth Low Energy contract between the CardioSynX mobile app and
the wearable. Firmware must follow it exactly; the app does not simulate
samples or invent readings.

The phone is the gateway. It receives raw ECG and pulse samples, builds the
backend's canonical `CTB1` binary recording, verifies the checksums, saves the
recording as a `.bin` file, and uploads it to `/sensor/uploads`.

## Advertising

- Advertise the primary service UUID below in the advertisement or scan
  response.
- Use a local name that starts with `CardioSynX` (for example
  `CardioSynX-4F21`).
- The app asks for an MTU of 247 on Android. Frames must still fit a 23-byte
  default MTU if negotiation is not available, so keep notifications at or
  below 20 payload bytes when possible, or negotiate before streaming.

## GATT service

| Object | UUID |
| --- | --- |
| Service | `8ec90001-f315-4f60-9fb8-838830daea50` |
| Control (write / write without response) | `8ec90002-f315-4f60-9fb8-838830daea50` |
| Data (notify) | `8ec90003-f315-4f60-9fb8-838830daea50` |
| Status (read / notify) | `8ec90004-f315-4f60-9fb8-838830daea50` |

Subscribe to the data characteristic before starting a stream. The status
characteristic is optional but strongly recommended; the app reads it on
connect and subscribes if it supports notifications.

Firmware must require an encrypted, bonded link (LE Secure Connections) for the
control and data characteristics and reject unauthenticated writes. Patient and
device identity are still checked by the backend on every upload.

## Data frames

Every notification on the data characteristic is one frame:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | Sync byte `0xA5` |
| 1 | 1 | Sync byte `0x5A` |
| 2 | 1 | Frame type |
| 3 | 1 | Payload length (0-255) |
| 4 | N | Payload |

| Type | Name | Payload |
| --- | --- | --- |
| `0x01` | Capture slice | Contiguous bytes of one finished `CTB1` recording |
| `0x02` | Sample pairs | Repeated little-endian `[ECG int16, PPG int16]` pairs |
| `0x03` | Status | UTF-8 JSON object |
| `0x04` | Device error | UTF-8 message shown to the patient |

The app tolerates frames split across notifications and multiple frames in one
notification. Keep each payload at or below 236 bytes.

### Sample pairs

Each pair is four bytes:

```text
int16 little-endian ECG, then int16 little-endian PPG
ECG is in ADC units, PPG is in ADC counts.
```

Send one pair per sample time. ECG and PPG must be sampled at the same instant.
The app accumulates pairs into a 30-second window at 125 Hz (3,750 pairs per
channel).

### Status JSON

Example:

```json
{
  "battery": 87,
  "firmware": "1.0.0",
  "device_id": "0d5f0a3e-...",
  "serial": "CT-4F21",
  "sample_rate_hz": 125,
  "streaming": true,
  "mode": "samples"
}
```

- `device_id` is the UUID issued by the hospital when the wearable was
  registered. It lets the phone match the radio to the correct record.
- `sample_rate_hz` must match the rate actually used for sample frames.
- `battery` is a percentage from 0 to 100.
- Unknown fields are ignored.

## Control commands

The app writes a frame of type `0x10` to the control characteristic. The first
payload byte is the command; any argument follows it.

| Command | Value | Meaning |
| --- | --- | --- |
| `START_SAMPLES` | `0x01` | Start streaming `[ECG, PPG]` sample pairs |
| `START_CAPTURE` | `0x02` | Start a device-built capture (optional) |
| `STOP` | `0x03` | Stop streaming or capture |
| `REQUEST_STATUS` | `0x04` | Publish the current status frame |
| `SET_SAMPLE_RATE` | `0x05` | Argument: uint16 little-endian target rate |
| `IDENTIFY` | `0x06` | Publish status including `device_id` |

The app starts `START_SAMPLES` when the patient opens live view or starts a
30-second recording. It sends `STOP` when live view ends or a recording is
complete.

## Capture slice mode (optional)

A firmware build can instead stream a complete `CTB1` recording in
`0x01` slices. The app reassembles slices by reading the `CTB1` magic and the
declared payload length, verifies the payload CRC-32 and the SHA-256 trailer,
then re-signs the packet for the patient and device UUIDs on the phone record.

If both modes are implemented, report `"mode": "samples"` or
`"mode": "capture"` in the status frame. The app currently requests sample
mode; capture-slice mode is accepted when the device sends it.

## What the phone does with a recording

1. Collects 3,750 pairs (30 seconds) at 125 Hz.
2. Builds a `CTB1` v1 packet: 128-byte header, little-endian int16 payload,
   payload CRC-32, SHA-256 trailer. Patient and device UUIDs come from the
   paired records on the server.
3. Verifies the packet with the same rules as the backend.
4. Writes `<packet-id>.bin` into the app's document directory.
5. Uploads it as multipart `file` to `POST /sensor/uploads` with
   `patient_id`, `device_id` and the packet ID as the idempotency key.
6. If the network is down, keeps the file and later sends all queued files to
   `POST /sensor/uploads/sync`.

The backend rejects malformed, truncated, out-of-range or incomplete packets.
The app never fabricates a missing channel or a missing recording.
