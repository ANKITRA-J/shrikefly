"""ShrikeFly binary serial framing (Protocol v1): COBS + CRC-32/ISO-HDLC + message contracts."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import List, Optional, Tuple

PROTOCOL_VERSION = 1
MAX_RAW_FRAME = 4096
FRAME_HEADER_SIZE = 8
FRAME_CRC_SIZE = 4
MAX_PAYLOAD = MAX_RAW_FRAME - FRAME_HEADER_SIZE - FRAME_CRC_SIZE  # 4084

MSG_HELLO_REQ = 0x01
MSG_HELLO = 0x02
MSG_SENSORY = 0x10
MSG_CONTROL = 0x11
MSG_ACK = 0x12
MSG_TELEMETRY = 0x20
MSG_TRACE = 0x21
MSG_METRICS = 0x22
MSG_ERROR = 0x7F

CTRL_RESET = 0
CTRL_PAUSE = 1
CTRL_RESUME = 2
CTRL_ABLATE_GROUP = 3
CTRL_RESTORE_GROUP = 4
CTRL_ENABLE_TRACE = 5
CTRL_DISABLE_TRACE = 6
CTRL_RESTORE_ALL = 7

# Telemetry flags bits
TFLAG_PAUSED = 1 << 0
TFLAG_SLOW_TIME = 1 << 1
TFLAG_COUNT_SATURATED = 1 << 2
TFLAG_STALE_CONTROL = 1 << 3
TFLAG_TRACE_ACTIVE = 1 << 4
TFLAG_MODEL_ERROR = 1 << 5
TFLAG_SYNTHETIC_FIXTURE = 1 << 6
TFLAG_FPGA_ACTIVE = 1 << 7


def crc32_hdlc(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def cobs_encode(data: bytes) -> bytes:
    """Consistent Overhead Byte Stuffing (COBS) without trailing 0x00 delimiter."""
    out = bytearray()
    code_idx = 0
    out.append(0)
    code = 1
    for b in data:
        if b == 0:
            out[code_idx] = code
            code_idx = len(out)
            out.append(0)
            code = 1
        else:
            out.append(b)
            code += 1
            if code == 0xFF:
                out[code_idx] = code
                code_idx = len(out)
                out.append(0)
                code = 1
    out[code_idx] = code
    return bytes(out)


def cobs_decode(encoded: bytes) -> bytes:
    """Decode COBS frame (delimiter 0x00 already stripped)."""
    if not encoded:
        raise ValueError("Empty COBS frame")
    out = bytearray()
    idx = 0
    n = len(encoded)
    while idx < n:
        code = encoded[idx]
        if code == 0:
            raise ValueError("Zero byte inside COBS stream")
        idx += 1
        copy_len = code - 1
        if idx + copy_len > n:
            raise ValueError("Truncated COBS block")
        for b in encoded[idx : idx + copy_len]:
            if b == 0:
                raise ValueError("Unexpected zero inside COBS block")
            out.append(b)
        idx += copy_len
        if code < 0xFF and idx < n:
            out.append(0)
    return bytes(out)


@dataclass(frozen=True)
class Frame:
    msg_type: int
    sequence: int
    payload: bytes


def encode_frame(msg_type: int, sequence: int, payload: bytes = b"") -> bytes:
    """Pack raw protocol v1 frame and COBS-encode with trailing 0x00 delimiter."""
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"Payload length {len(payload)} exceeds {MAX_PAYLOAD}")
    header = struct.pack("<BBHI", PROTOCOL_VERSION, msg_type, len(payload), sequence & 0xFFFFFFFF)
    body = header + payload
    crc = crc32_hdlc(body)
    raw = body + struct.pack("<I", crc)
    return cobs_encode(raw) + b"\x00"


def decode_raw_frame(raw: bytes) -> Frame:
    """Validate raw frame bytes (after COBS decoding) and return Frame."""
    if len(raw) < FRAME_HEADER_SIZE + FRAME_CRC_SIZE or len(raw) > MAX_RAW_FRAME:
        raise ValueError(f"Invalid raw frame length={len(raw)}")
    version, msg_type, length, sequence = struct.unpack_from("<BBHI", raw, 0)
    if version != PROTOCOL_VERSION:
        raise ValueError(f"Unknown protocol version={version}")
    if len(raw) != FRAME_HEADER_SIZE + length + FRAME_CRC_SIZE:
        raise ValueError(f"Length field mismatch: header={length}, total={len(raw)}")
    expected_crc = struct.unpack_from("<I", raw, FRAME_HEADER_SIZE + length)[0]
    actual_crc = crc32_hdlc(raw[: FRAME_HEADER_SIZE + length])
    if expected_crc != actual_crc:
        raise ValueError(f"CRC mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}")
    payload = raw[FRAME_HEADER_SIZE : FRAME_HEADER_SIZE + length]
    return Frame(msg_type=msg_type, sequence=sequence, payload=payload)


class StreamDecoder:
    """Bounded COBS stream parser that recovers cleanly at 0x00 delimiters."""

    def __init__(self, max_encoded_bytes: int = 4200):
        self._buf = bytearray()
        self._overflowed = False
        self._max_encoded_bytes = max_encoded_bytes
        self.error_count = 0

    def feed(self, chunk: bytes) -> List[Frame]:
        frames: List[Frame] = []
        for b in chunk:
            if b == 0:
                if self._overflowed:
                    self._buf.clear()
                    self._overflowed = False
                    self.error_count += 1
                elif len(self._buf) > 0:
                    try:
                        raw = cobs_decode(bytes(self._buf))
                        frames.append(decode_raw_frame(raw))
                    except ValueError:
                        self.error_count += 1
                    finally:
                        self._buf.clear()
            else:
                if self._overflowed:
                    continue
                if len(self._buf) >= self._max_encoded_bytes:
                    self._buf.clear()
                    self._overflowed = True
                else:
                    self._buf.append(b)
        return frames


# ---- Specific Message Payload Builders / Decoders ----

@dataclass(frozen=True)
class HelloMessage:
    session: int
    n_neurons: int
    n_edges: int
    dt_us: int
    clusters: int
    profile: int
    backend: int
    model_sha256: bytes


@dataclass(frozen=True)
class TelemetryMessage:
    session: int
    tick: int
    window_ticks: int
    flags: int
    latest_tick_us: int
    missed_deadlines: int
    dropped_frames: int
    escape_event_count: int
    motor_left: int
    motor_right: int
    decoded_heading_cdeg: int
    cluster_counts: Tuple[int, ...]


@dataclass(frozen=True)
class AckMessage:
    session: int
    original_sequence: int
    status: int
    effective_tick: int


@dataclass(frozen=True)
class TraceMessage:
    session: int
    tick: int
    bitmap_bytes: bytes


@dataclass(frozen=True)
class MetricsMessage:
    session: int
    tick: int
    p50_us: int
    p95_us: int
    p99_us: int
    max_us: int
    active_neurons_last: int
    edge_visits_last: int
    free_internal_heap: int
    min_free_internal_heap: int
    largest_free_block: int
    stack_hwm_sim: int
    stack_hwm_io: int
    backend: int
    profile: int


def pack_metrics_payload(msg: MetricsMessage) -> bytes:
    """Pack 48-byte MetricsMessage matching C++ sf_build_metrics_payload."""
    return struct.pack(
        "<IIIIIIIIIIHHHBB",
        msg.session,
        msg.tick,
        msg.p50_us,
        msg.p95_us,
        msg.p99_us,
        msg.max_us,
        msg.active_neurons_last,
        msg.edge_visits_last,
        msg.free_internal_heap,
        msg.min_free_internal_heap,
        msg.largest_free_block,
        msg.stack_hwm_sim,
        msg.stack_hwm_io,
        msg.backend,
        msg.profile,
    )


def pack_sensory_payload(
    session: int,
    apply_tick: int,
    landmark_cdeg: int,
    angular_vel_cdeg_s: int,
    loom_u16: int,
    goal_cdeg: int,
) -> bytes:
    vel_clipped = max(-32768, min(32767, int(angular_vel_cdeg_s)))
    loom_clipped = max(0, min(65535, int(loom_u16)))
    return struct.pack(
        "<IIhhHh",
        session & 0xFFFFFFFF,
        apply_tick & 0xFFFFFFFF,
        int(landmark_cdeg),
        vel_clipped,
        loom_clipped,
        int(goal_cdeg),
    )


def unpack_sensory_payload(payload: bytes) -> Tuple[int, int, int, int, int, int]:
    if len(payload) != 16:
        raise ValueError(f"SENSORY payload must be 16 bytes, got {len(payload)}")
    return struct.unpack("<IIhhHh", payload)


def pack_control_payload(session: int, opcode: int, arg_u16: Optional[int] = None) -> bytes:
    if opcode in (CTRL_ABLATE_GROUP, CTRL_RESTORE_GROUP, CTRL_ENABLE_TRACE):
        if arg_u16 is None:
            raise ValueError(f"CONTROL opcode {opcode} requires u16 argument")
        if opcode == CTRL_ENABLE_TRACE and arg_u16 == 0:
            raise ValueError("enable_trace interval must be nonzero")
        return struct.pack("<IBH", session & 0xFFFFFFFF, opcode, arg_u16)
    if arg_u16 is not None:
        raise ValueError(f"CONTROL opcode {opcode} takes no argument")
    return struct.pack("<IB", session & 0xFFFFFFFF, opcode)


def unpack_hello_payload(payload: bytes) -> HelloMessage:
    if len(payload) != 52:
        raise ValueError(f"HELLO payload must be 52 bytes, got {len(payload)}")
    session, n, m, dt_us, clusters, profile, backend, sha = struct.unpack("<IIIIHBB32s", payload)
    return HelloMessage(session, n, m, dt_us, clusters, profile, backend, sha)


def pack_hello_payload(msg: HelloMessage) -> bytes:
    return struct.pack(
        "<IIIIHBB32s",
        msg.session,
        msg.n_neurons,
        msg.n_edges,
        msg.dt_us,
        msg.clusters,
        msg.profile,
        msg.backend,
        msg.model_sha256,
    )


def unpack_ack_payload(payload: bytes) -> AckMessage:
    if len(payload) != 13:
        raise ValueError(f"ACK payload must be 13 bytes, got {len(payload)}")
    session, orig_seq, status, eff_tick = struct.unpack("<IIBI", payload)
    return AckMessage(session, orig_seq, status, eff_tick)


def unpack_telemetry_payload(payload: bytes) -> TelemetryMessage:
    if len(payload) < 34 or (len(payload) - 34) % 2 != 0:
        raise ValueError(f"Invalid TELEMETRY length {len(payload)}")
    (
        session,
        tick,
        window_ticks,
        flags,
        latest_tick_us,
        missed_deadlines,
        dropped_frames,
        escape_event_count,
        motor_left,
        motor_right,
        decoded_heading_cdeg,
    ) = struct.unpack_from("<IIHHIIIIhhh", payload, 0)
    c_count = (len(payload) - 34) // 2
    counts = struct.unpack_from(f"<{c_count}H", payload, 34)
    return TelemetryMessage(
        session=session,
        tick=tick,
        window_ticks=window_ticks,
        flags=flags,
        latest_tick_us=latest_tick_us,
        missed_deadlines=missed_deadlines,
        dropped_frames=dropped_frames,
        escape_event_count=escape_event_count,
        motor_left=motor_left,
        motor_right=motor_right,
        decoded_heading_cdeg=decoded_heading_cdeg,
        cluster_counts=counts,
    )


def pack_telemetry_payload(msg: TelemetryMessage) -> bytes:
    header = struct.pack(
        "<IIHHIIIIhhh",
        msg.session,
        msg.tick,
        msg.window_ticks,
        msg.flags,
        msg.latest_tick_us,
        msg.missed_deadlines,
        msg.dropped_frames,
        msg.escape_event_count,
        msg.motor_left,
        msg.motor_right,
        msg.decoded_heading_cdeg,
    )
    return header + struct.pack(f"<{len(msg.cluster_counts)}H", *msg.cluster_counts)


def unpack_trace_payload(payload: bytes) -> TraceMessage:
    if len(payload) < 10:
        raise ValueError("TRACE payload too short")
    session, tick, blen = struct.unpack_from("<IIH", payload, 0)
    if len(payload) != 10 + blen:
        raise ValueError("TRACE bitmap length mismatch")
    return TraceMessage(session=session, tick=tick, bitmap_bytes=payload[10:])


def unpack_metrics_payload(payload: bytes) -> MetricsMessage:
    if len(payload) != 48:
        raise ValueError(f"METRICS payload must be 48 bytes, got {len(payload)}")
    vals = struct.unpack("<IIIIIIIIIIHHHBB", payload)
    return MetricsMessage(
        session=vals[0],
        tick=vals[1],
        p50_us=vals[2],
        p95_us=vals[3],
        p99_us=vals[4],
        max_us=vals[5],
        active_neurons_last=vals[6],
        edge_visits_last=vals[7],
        free_internal_heap=vals[8],
        min_free_internal_heap=vals[9],
        largest_free_block=vals[10],
        stack_hwm_sim=vals[11],
        stack_hwm_io=vals[12],
        backend=vals[13],
        profile=vals[14],
    )


def pack_ack_payload(msg: AckMessage) -> bytes:
    return struct.pack("<IIBI", msg.session, msg.original_sequence, msg.status, msg.effective_tick)


def pack_trace_payload(msg: TraceMessage) -> bytes:
    return struct.pack("<IIH", msg.session, msg.tick, len(msg.bitmap_bytes)) + msg.bitmap_bytes


def pack_error_payload(session: int, err_code: int, message: str) -> bytes:
    msg_bytes = message.encode("utf-8", errors="replace")[: MAX_PAYLOAD - 6]
    return struct.pack("<IH", session & 0xFFFFFFFF, err_code & 0xFFFF) + msg_bytes


def unpack_error_payload(payload: bytes) -> Tuple[int, int, str]:
    if len(payload) < 6:
        raise ValueError("ERROR payload too short")
    session, err_code = struct.unpack_from("<IH", payload, 0)
    msg = payload[6:].decode("utf-8", errors="replace")
    return session, err_code, msg
