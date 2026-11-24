"""Contract tests for the versioned binary sensor packet v1."""

from __future__ import annotations

import struct
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np

from sensor.binary_packet import (
    decode_packet,
    encode_packet,
    packet_sha256,
    read_packet_file,
)
from sensor.binary_packet_schema import (
    HEADER_LENGTH,
    TRAILER_LENGTH,
    BinarySensorPacket,
    ChannelLayout,
    Encoding,
    PacketFlag,
    PacketRejected,
    RejectionCode,
    Unit,
    describe_format,
)
from tests.fixtures.synthetic_packets import (
    CAPTURE_US,
    DEVICE_ID,
    FS,
    PACKET_ID,
    PATIENT_ID,
    build_synthetic_packet,
    synthetic_waveforms,
)


def _code(exc: PacketRejected) -> RejectionCode:
    return exc.code


class BinaryPacketTests(unittest.TestCase):
    def setUp(self):
        self.ecg, self.ppg = synthetic_waveforms()

    def _packet(self, **kwargs) -> bytes:
        return build_synthetic_packet(**kwargs)

    def _mutate(self, data: bytes, offset: int, value: int,
                fmt: str = "B") -> bytes:
        out = bytearray(data)
        struct.pack_into("<" + fmt, out, offset, value)
        return bytes(out)

    def _assert_decode_rejects(self, data: bytes, code: RejectionCode):
        with self.assertRaises(PacketRejected) as ctx:
            decode_packet(data)
        self.assertEqual(_code(ctx.exception), code)

    # -- round trips -------------------------------------------------------
    def test_int16_roundtrip(self):
        data = self._packet()
        packet = decode_packet(data)
        self.assertIsInstance(packet, BinarySensorPacket)
        self.assertEqual(packet.metadata.packet_id, PACKET_ID)
        self.assertEqual(packet.metadata.patient_id, PATIENT_ID)
        self.assertEqual(packet.metadata.device_id, DEVICE_ID)
        self.assertEqual(packet.metadata.capture_start_us, CAPTURE_US)
        self.assertEqual(packet.metadata.sample_rate_hz, FS)
        self.assertEqual(packet.metadata.channel_layout, ChannelLayout.ECG_PPG)
        self.assertEqual(packet.metadata.ecg_encoding, Encoding.INT16)
        self.assertTrue(packet.metadata.has_ecg)
        self.assertTrue(packet.metadata.has_ppg)
        self.assertIsNotNone(packet.ecg)
        self.assertIsNotNone(packet.ppg)
        self.assertEqual(packet.ecg.dtype, np.float64)
        self.assertEqual(packet.ppg.dtype, np.float64)
        np.testing.assert_allclose(packet.ecg, np.rint(self.ecg))
        np.testing.assert_allclose(packet.ppg, np.rint(self.ppg))
        self.assertEqual(len(packet.metadata.payload_sha256), 64)
        self.assertEqual(len(data), HEADER_LENGTH + TRAILER_LENGTH +
                         packet.metadata.payload_length)

    def test_float32_roundtrip(self):
        data = self._packet(ecg_encoding=Encoding.FLOAT32,
                            ppg_encoding=Encoding.FLOAT32)
        packet = decode_packet(data)
        np.testing.assert_allclose(packet.ecg, self.ecg, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(packet.ppg, self.ppg, rtol=1e-6, atol=1e-5)

    def test_encoding_is_deterministic(self):
        first = self._packet()
        second = self._packet()
        self.assertEqual(first, second)
        self.assertEqual(packet_sha256(first), packet_sha256(second))

    def test_scaling_and_offset_are_applied(self):
        ecg = np.full(250, 1.0)
        ppg = np.full(250, 2.0)
        data = encode_packet(
            ecg, ppg,
            packet_id=PACKET_ID, patient_id=PATIENT_ID, device_id=DEVICE_ID,
            capture_start_us=CAPTURE_US, sample_rate_hz=FS,
            ecg_scale=0.01, ecg_offset=-5.0,
            ppg_scale=0.1, ppg_offset=0.0,
        )
        packet = decode_packet(data)
        np.testing.assert_allclose(packet.ecg, ecg, rtol=0, atol=0.0051)
        np.testing.assert_allclose(packet.ppg, ppg, rtol=0, atol=0.051)

    def test_single_channel_is_valid(self):
        data = encode_packet(
            self.ecg, None,
            packet_id=PACKET_ID, patient_id=PATIENT_ID, device_id=DEVICE_ID,
            capture_start_us=CAPTURE_US, sample_rate_hz=FS,
        )
        packet = decode_packet(data)
        self.assertEqual(packet.metadata.channel_layout, ChannelLayout.ECG)
        self.assertIsNone(packet.ppg)
        self.assertEqual(packet.metadata.ppg_count, 0)

    # -- header/format rejection ------------------------------------------
    def test_bad_magic(self):
        data = bytearray(self._packet())
        data[:4] = b"XXXX"
        self._assert_decode_rejects(bytes(data), RejectionCode.BAD_MAGIC)

    def test_unsupported_version(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 4, 2, "H"),
            RejectionCode.UNSUPPORTED_VERSION)

    def test_bad_header_length(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 6, 64, "H"),
            RejectionCode.BAD_HEADER_LENGTH)

    def test_bad_endian(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 73, 1),
            RejectionCode.BAD_ENDIAN)

    def test_bad_encoding(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 74, 9),
            RejectionCode.BAD_ENCODING)

    def test_bad_ecg_unit(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 76, int(Unit.ARBITRARY)),
            RejectionCode.BAD_UNIT)

    def test_bad_sample_rate(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 68, 0, "I"),
            RejectionCode.BAD_SAMPLE_RATE)

    def test_bad_capture_timestamp(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 60, 0, "Q"),
            RejectionCode.BAD_TIMESTAMP)

    def test_bad_adc_bits_for_int16(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 78, 17),
            RejectionCode.BAD_ADC_BITS)

    def test_unsupported_sync(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 79, 1),
            RejectionCode.BAD_SYNC)

    def test_unsupported_flags(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 8, 0x100, "I"),
            RejectionCode.UNSUPPORTED_FLAGS)

    def test_non_zero_reserved(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 120, 1, "I"),
            RejectionCode.BAD_RESERVED)

    def test_channel_flag_mismatch(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 72, int(ChannelLayout.ECG)),
            RejectionCode.CHANNEL_FLAG_MISMATCH)

    # -- length/integrity rejection ---------------------------------------
    def test_truncated_packet(self):
        data = self._packet()
        self._assert_decode_rejects(data[:-5], RejectionCode.TRUNCATED)

    def test_header_only_is_truncated(self):
        self._assert_decode_rejects(
            self._packet()[:HEADER_LENGTH], RejectionCode.TRUNCATED)

    def test_extra_bytes(self):
        self._assert_decode_rejects(
            self._packet() + b"\x00", RejectionCode.EXTRA_BYTES)

    def test_oversized_packet(self):
        with self.assertRaises(PacketRejected) as ctx:
            decode_packet(self._packet(), max_bytes=32)
        self.assertEqual(_code(ctx.exception), RejectionCode.TOO_LARGE)

    def test_crc_mismatch(self):
        data = bytearray(self._packet())
        data[HEADER_LENGTH] ^= 0xFF
        self._assert_decode_rejects(bytes(data), RejectionCode.BAD_CRC32)

    def test_sha256_mismatch(self):
        data = bytearray(self._packet())
        data[-1] ^= 0xFF
        self._assert_decode_rejects(bytes(data), RejectionCode.BAD_SHA256)

    def test_bad_payload_length(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 112, 1, "I"),
            RejectionCode.BAD_LENGTH)

    def test_bad_ppg_offset(self):
        self._assert_decode_rejects(
            self._mutate(self._packet(), 108, 0, "I"),
            RejectionCode.BAD_OFFSETS)

    # -- sample/window rejection ------------------------------------------
    def test_window_too_short(self):
        data = self._packet(samples=50)
        self._assert_decode_rejects(data, RejectionCode.TOO_SHORT)

    def test_empty_packet(self):
        self._assert_decode_rejects(b"", RejectionCode.EMPTY)

    def test_missing_channels_on_encode(self):
        with self.assertRaises(PacketRejected) as ctx:
            encode_packet(
                None, None,
                packet_id=PACKET_ID, patient_id=PATIENT_ID,
                device_id=DEVICE_ID, capture_start_us=CAPTURE_US,
                sample_rate_hz=FS)
        self.assertEqual(_code(ctx.exception),
                         RejectionCode.MISSING_CHANNEL)

    def test_empty_channel_on_encode(self):
        with self.assertRaises(PacketRejected) as ctx:
            encode_packet(
                np.array([]), self.ppg,
                packet_id=PACKET_ID, patient_id=PATIENT_ID,
                device_id=DEVICE_ID, capture_start_us=CAPTURE_US,
                sample_rate_hz=FS)
        self.assertEqual(_code(ctx.exception), RejectionCode.EMPTY)

    def test_non_finite_sample(self):
        bad = np.array(self.ecg, copy=True)
        bad[3] = np.nan
        with self.assertRaises(PacketRejected) as ctx:
            encode_packet(
                bad, self.ppg,
                packet_id=PACKET_ID, patient_id=PATIENT_ID,
                device_id=DEVICE_ID, capture_start_us=CAPTURE_US,
                sample_rate_hz=FS)
        self.assertEqual(_code(ctx.exception), RejectionCode.NON_FINITE)

    def test_int16_out_of_range(self):
        bad = np.full(250, 40000.0)
        with self.assertRaises(PacketRejected) as ctx:
            encode_packet(
                bad, self.ppg,
                packet_id=PACKET_ID, patient_id=PATIENT_ID,
                device_id=DEVICE_ID, capture_start_us=CAPTURE_US,
                sample_rate_hz=FS)
        self.assertEqual(_code(ctx.exception), RejectionCode.OUT_OF_RANGE)

    def test_adc_resolution_is_enforced(self):
        bad = np.full(250, 5000.0)
        with self.assertRaises(PacketRejected) as ctx:
            encode_packet(
                bad, self.ppg,
                packet_id=PACKET_ID, patient_id=PATIENT_ID,
                device_id=DEVICE_ID, capture_start_us=CAPTURE_US,
                sample_rate_hz=FS, adc_bits=12)
        self.assertEqual(_code(ctx.exception), RejectionCode.OUT_OF_RANGE)
        good = encode_packet(
            np.full(250, 2000.0), self.ppg,
            packet_id=PACKET_ID, patient_id=PATIENT_ID, device_id=DEVICE_ID,
            capture_start_us=CAPTURE_US, sample_rate_hz=FS, adc_bits=12)
        self.assertEqual(decode_packet(good).metadata.adc_bits, 12)

    def test_bad_scale(self):
        with self.assertRaises(PacketRejected) as ctx:
            encode_packet(
                self.ecg, self.ppg,
                packet_id=PACKET_ID, patient_id=PATIENT_ID,
                device_id=DEVICE_ID, capture_start_us=CAPTURE_US,
                sample_rate_hz=FS, ecg_scale=0.0)
        self.assertEqual(_code(ctx.exception), RejectionCode.BAD_SCALING)

    def test_bad_uuid_on_encode(self):
        with self.assertRaises(PacketRejected) as ctx:
            encode_packet(
                self.ecg, self.ppg,
                packet_id="not-a-uuid", patient_id=PATIENT_ID,
                device_id=DEVICE_ID, capture_start_us=CAPTURE_US,
                sample_rate_hz=FS)
        self.assertEqual(_code(ctx.exception), RejectionCode.BAD_PACKET_ID)

    # -- metadata/format ---------------------------------------------------
    def test_format_descriptor(self):
        info = describe_format()
        self.assertEqual(info["magic"], "CTB1")
        self.assertEqual(info["format_version"], 1)
        self.assertEqual(info["header_length"], HEADER_LENGTH)
        self.assertEqual(info["byte_order"], "little-endian")
        self.assertEqual(info["checksum"],
                         "crc32(payload) + sha256(header+payload)")

    def test_min_window_matches_twin_contract(self):
        from twin.state_schema import MIN_WINDOW_SECONDS
        from sensor.binary_packet_schema import MIN_WINDOW_SECONDS as BIN_MIN
        self.assertEqual(BIN_MIN, MIN_WINDOW_SECONDS)

    def test_metadata_dict_has_no_samples(self):
        metadata = decode_packet(self._packet()).to_metadata_dict()
        self.assertNotIn("ecg", metadata)
        self.assertNotIn("ppg", metadata)
        self.assertNotIn("samples", metadata)
        self.assertEqual(metadata["packet_id"], str(PACKET_ID))
        self.assertEqual(metadata["format_version"], 1)

    def test_raw_retention_flag(self):
        data = encode_packet(
            self.ecg, self.ppg,
            packet_id=PACKET_ID, patient_id=PATIENT_ID, device_id=DEVICE_ID,
            capture_start_us=CAPTURE_US, sample_rate_hz=FS,
            flags=int(PacketFlag.RAW_RETENTION_REQUESTED))
        packet = decode_packet(data)
        self.assertTrue(packet.metadata.raw_retention_requested)

    def test_read_packet_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.bin"
            path.write_bytes(self._packet())
            packet = read_packet_file(path)
            self.assertEqual(packet.metadata.packet_id, PACKET_ID)

    def test_uuid_roundtrip_variants(self):
        data = encode_packet(
            self.ecg, self.ppg,
            packet_id=str(uuid.uuid4()),
            patient_id=str(uuid.uuid4()),
            device_id=str(uuid.uuid4()),
            capture_start_us=CAPTURE_US, sample_rate_hz=FS)
        packet = decode_packet(data)
        self.assertIsInstance(packet.metadata.packet_id, uuid.UUID)


if __name__ == "__main__":
    unittest.main()
