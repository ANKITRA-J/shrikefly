"""
desktop/serial_link.py
======================
Threaded non-blocking USB CDC transport for Vicharak Shrike-Fi (ESP32-S3) using Protocol v1.
Implements explicit port discovery, COBS+CRC32 framing, HELLO handshake with SHA-256 model
verification, SENSORY/CONTROL dispatch, and board metrics/telemetry buffering.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
import serial
import serial.tools.list_ports

from reference.protocol import (
    CTRL_ABLATE_GROUP,
    CTRL_DISABLE_TRACE,
    CTRL_ENABLE_TRACE,
    CTRL_PAUSE,
    CTRL_RESET,
    CTRL_RESTORE_ALL,
    CTRL_RESTORE_GROUP,
    CTRL_RESUME,
    MSG_ACK,
    MSG_ERROR,
    MSG_HELLO,
    MSG_HELLO_REQ,
    MSG_METRICS,
    MSG_SENSORY,
    MSG_CONTROL,
    MSG_TELEMETRY,
    MSG_TRACE,
    AckMessage,
    HelloMessage,
    MetricsMessage,
    StreamDecoder,
    TelemetryMessage,
    TraceMessage,
    encode_frame,
    pack_control_payload,
    pack_sensory_payload,
    unpack_ack_payload,
    unpack_error_payload,
    unpack_hello_payload,
    unpack_metrics_payload,
    unpack_telemetry_payload,
    unpack_trace_payload,
)


def list_candidate_ports() -> List[dict]:
    """Return all available serial ports (USB CDC / UART) without guessing index 0."""
    out = []
    for p in serial.tools.list_ports.comports():
        out.append({
            "device": p.device,
            "description": p.description or "",
            "vid": p.vid,
            "pid": p.pid,
            "hwid": p.hwid or "",
        })
    return out


def detect_board_ports(prefer: str = "cdc") -> List[str]:
    """Return ordered ESP32-S3 USB CDC (/dev/cu.usbmodem*) and USB-UART (/dev/cu.usbserial*) ports."""
    modem_cands = []
    uart_cands = []
    for p in list_candidate_ports():
        dev = p["device"]
        low = (dev + " " + p["description"] + " " + p["hwid"]).lower()
        if any(x in low for x in ("bluetooth", "debug-console", "htws")):
            continue
        if "usbmodem" in low or p["vid"] == 0x303A:
            modem_cands.append(dev)
        elif "usbserial" in low or "wchusb" in low or "slab" in low or p["vid"] in (0x10C4, 0x1A86, 0x0403):
            uart_cands.append(dev)
    modem_cands = sorted(modem_cands)
    uart_cands = sorted(uart_cands)
    return (uart_cands + modem_cands) if prefer == "uart" else (modem_cands + uart_cands)


def detect_board_port(prefer: str = "cdc") -> Optional[str]:
    """Return top candidate serial port matching preference ('cdc' for runtime, 'uart' for flash)."""
    ports = detect_board_ports(prefer=prefer)
    return ports[0] if ports else None


@dataclass
class LinkStats:
    rx_frames: int = 0
    tx_frames: int = 0
    rx_crc_errors: int = 0
    last_rx_time: float = 0.0
    last_ack: Optional[AckMessage] = None
    last_error: str = ""


class SerialBoardLink:
    """Manages one live binary connection to ESP32-S3 over pyserial."""

    def __init__(self, port: str, baud: Optional[int] = None, expected_sha256_hex: Optional[str] = None):
        self.port = port
        if baud is None:
            low = port.lower()
            self.baud = 460800 if ("usbserial" in low or "wchusb" in low or "slab" in low) else 921600
        else:
            self.baud = baud
        self.expected_sha256_hex = expected_sha256_hex

        self._ser: Optional[serial.Serial] = None
        self._stop = threading.Event()
        self._rx_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._tx_seq = 1

        self.decoder = StreamDecoder()
        self.stats = LinkStats()
        self.hello: Optional[HelloMessage] = None
        self.latest_telemetry: Optional[TelemetryMessage] = None
        self.latest_metrics: Optional[MetricsMessage] = None
        self.latest_trace: Optional[TraceMessage] = None
        self.latest_trace_vec: Optional[np.ndarray] = None
        self.latest_trace_seq: int = 0
        self.sha_mismatch: bool = False
        self.connected: bool = False
        self._need_rehello: bool = False
        self._last_rehello_req_t: float = 0.0

    def connect(self, timeout_s: float = 3.0) -> HelloMessage:
        is_native_usb = "usbmodem" in self.port.lower()
        self._ser = serial.Serial(timeout=0.02, write_timeout=0.5, dsrdtr=False, rtscts=False)
        self._ser.port = self.port
        self._ser.baudrate = self.baud
        self._ser.dtr = is_native_usb
        self._ser.rts = False
        self._ser.open()
        time.sleep(0.15)
        self._ser.reset_input_buffer()
        self._stop.clear()
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx_thread.start()
        self.connected = True

        # Wait briefly in case board resets on CDC open, then send HELLO_REQ
        deadline = time.monotonic() + timeout_s
        next_req = 0.0
        while time.monotonic() < deadline:
            with self._lock:
                if self.hello is not None:
                    return self.hello
            if time.monotonic() >= next_req:
                self._send_raw(MSG_HELLO_REQ, b"")
                next_req = time.monotonic() + 0.35
            time.sleep(0.02)

        self.close()
        raise TimeoutError(f"No valid HELLO handshake received from {self.port} within {timeout_s:.1f}s")

    def close(self) -> None:
        self._stop.set()
        self.connected = False
        if self._rx_thread and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.5)
        if self._ser and self._ser.is_open:
            try:
                self._ser.close()
            except Exception:
                pass
        self._ser = None

    def _send_raw(self, msg_type: int, payload: bytes) -> int:
        if not self._ser or not self._ser.is_open:
            return 0
        with self._lock:
            seq = self._tx_seq
            self._tx_seq += 1
            wire = encode_frame(msg_type, seq, payload)
            try:
                self._ser.write(wire)
                self.stats.tx_frames += 1
            except serial.SerialException as exc:
                self.stats.last_error = str(exc)
                self.connected = False
            return seq

    def send_sensory(self, landmark_cdeg: int, angular_vel_cdeg_s: int, loom_u16: int, goal_cdeg: int = -32768) -> int:
        with self._lock:
            sess = self.hello.session if self.hello else 0
        payload = pack_sensory_payload(sess, 0, landmark_cdeg, angular_vel_cdeg_s, loom_u16, goal_cdeg)
        return self._send_raw(MSG_SENSORY, payload)

    def send_control(self, opcode: int, arg_u16: Optional[int] = None) -> int:
        with self._lock:
            sess = self.hello.session if self.hello else 0
        payload = pack_control_payload(sess, opcode, arg_u16)
        return self._send_raw(MSG_CONTROL, payload)

    def enable_trace(self, interval_ticks: int = 35) -> int:
        return self.send_control(CTRL_ENABLE_TRACE, max(1, int(interval_ticks)))

    def disable_trace(self) -> int:
        return self.send_control(CTRL_DISABLE_TRACE)

    def _rx_loop(self) -> None:
        while not self._stop.is_set() and self._ser and self._ser.is_open:
            try:
                waiting = self._ser.in_waiting
                chunk = self._ser.read(max(1, min(waiting, 4096)))
                if not chunk:
                    continue
                frames = self.decoder.feed(chunk)
                now = time.monotonic()
                send_rehello = False
                with self._lock:
                    self.stats.rx_crc_errors = self.decoder.error_count
                    for f in frames:
                        self.stats.rx_frames += 1
                        self.stats.last_rx_time = now
                        self._dispatch_locked(f.msg_type, f.payload)
                    if self._need_rehello and (now - self._last_rehello_req_t) >= 0.25:
                        self._need_rehello = False
                        self._last_rehello_req_t = now
                        send_rehello = True
                if send_rehello:
                    self._send_raw(MSG_HELLO_REQ, b"")
            except Exception as exc:
                with self._lock:
                    self.stats.last_error = str(exc)
                    self.connected = False
                break

    def _dispatch_locked(self, msg_type: int, payload: bytes) -> None:
        try:
            if msg_type == MSG_HELLO:
                h = unpack_hello_payload(payload)
                self.hello = h
                self._need_rehello = False
                if self.expected_sha256_hex:
                    self.sha_mismatch = (h.model_sha256.hex() != self.expected_sha256_hex)
            elif msg_type == MSG_TELEMETRY:
                t = unpack_telemetry_payload(payload)
                if self.hello is not None and t.session != self.hello.session:
                    # Board rebooted or rotated session without us catching HELLO
                    self._need_rehello = True
                self.latest_telemetry = t
            elif msg_type == MSG_METRICS:
                self.latest_metrics = unpack_metrics_payload(payload)
            elif msg_type == MSG_TRACE:
                tr = unpack_trace_payload(payload)
                self.latest_trace = tr
                n = self.hello.n_neurons if self.hello else (len(tr.bitmap_bytes) * 8)
                bits = np.unpackbits(np.frombuffer(tr.bitmap_bytes, dtype=np.uint8), bitorder="little")
                self.latest_trace_vec = bits[:n].astype(np.float32)
                self.latest_trace_seq += 1
            elif msg_type == MSG_ACK:
                ack = unpack_ack_payload(payload)
                self.stats.last_ack = ack
                if ack.status == 3:
                    self._need_rehello = True
            elif msg_type == MSG_ERROR:
                _, code, msg = unpack_error_payload(payload)
                self.stats.last_error = f"Board ERR {code}: {msg}"
        except ValueError as exc:
            self.stats.last_error = f"Malformed payload: {exc}"
