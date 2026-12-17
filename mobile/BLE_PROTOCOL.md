# CardioSynX wearable radio profile (BinaryPacket)

This is the Bluetooth Low Energy contract between the CardioSynX mobile app and
the wearable hardware.

The phone is the gateway. It receives packed `BinaryPacket` notifications,
discards non-credible packets (`flag != 0`), collects `125 * 30 = 3,750`
credible samples (`150` valid packets), builds the backend's canonical `CTB1`
binary recording, verifies the checksums, saves the recording as a `.bin` file,
and uploads it to `/sensor/uploads`.

## Advertising

- Local name prefix: `CardioSynX`.
- The app scans all nearby BLE peripherals and matches any device whose name
  starts with `CardioSynX` (or advertises the default service UUID).
- The app requests an MTU of `247` on Android so each 212-byte `BinaryPacket`
  fits in a single notification.

## GATT service (2 characteristics, discovered on connect)

On connect, the app discovers the wearable's custom GATT service and binds:
- **Control (Read / Write):** accepts ASCII uppercase `"START"` and `"STOP"`;
  firmware responds `"OK"`.
- **Stream (Notify only):** pushes 212-byte `BinaryPacket` structs at `125 Hz`
  (25 samples per packet = 5 packets/sec).

## Stream packet (`BinaryPacket`, 212 bytes, little-endian)

Every notification on the Stream characteristic carries one packed
`BinaryPacket` with `BUFFER_SIZE = 25`:

```c
struct __attribute__((packed)) BinaryPacket {
    uint16_t magic;         // 0x4354
    uint8_t  version;       // 1
    uint8_t  flag;          // 0 = credible, 1 = not credible (e.g. lead-off)
    uint32_t packetNumber;

    int32_t  ECG[25];       // 24-bit signed in 32-bit container -> divide by 256 (2^8)
    uint32_t PPG[25];       // 18-bit unsigned in 32-bit container -> divide by 4 (2^2)

    int16_t  HEARTRATE;     // BPM
    int16_t  SPO2;          // %
};
```

- **Credibility (`flag`):** Only packets with `flag == 0` are kept. Packets
  with `flag != 0` (lead-off detection or interruption) are discarded.
- **Dropped packets & completion:** The app tracks `packetNumber` for dropped
  BLE packets and completes a recording once `125 * 30 = 3,750` credible
  samples (`150` valid packets of `25` samples) arrive, regardless of elapsed
  wall-clock seconds.
- **Scaling:** `ECG` is divided by `256` and `PPG` by `4` before packing into
  `CTB1` `int16` samples.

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
