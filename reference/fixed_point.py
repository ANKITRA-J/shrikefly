"""Deterministic fixed-point arithmetic matching the ShrikeFly C++ embedded kernel."""

from __future__ import annotations

import numpy as np


def round_away_div(num: int, den: int) -> int:
    """Round integer quotient num/den to nearest integer, ties away from zero."""
    if den <= 0:
        raise ValueError(f"Denominator must be positive, got {den}")
    if num >= 0:
        return (num + (den // 2)) // den
    return -(((-num) + (den // 2)) // den)


def round_away_div_array(num: np.ndarray, den: int) -> np.ndarray:
    """Vectorized round_away_div on integer NumPy arrays using int64 intermediates."""
    if den <= 0:
        raise ValueError(f"Denominator must be positive, got {den}")
    arr = np.asarray(num, dtype=np.int64)
    half = den // 2
    pos = (arr + half) // den
    neg = -(((-arr) + half) // den)
    return np.where(arr >= 0, pos, neg)


def quantize_weight(w_norm: float, weight_unit: int, weight_bits: int, voltage_unit: int = 4096) -> int:
    """Quantize a normalized voltage weight contribution w into signed integer code."""
    if weight_unit <= 0:
        raise ValueError(f"weight_unit must be positive, got {weight_unit}")
    scaled = w_norm * float(voltage_unit) / float(weight_unit)
    # Use exact half-away-from-zero on float before clipping
    if scaled >= 0.0:
        q = int(np.floor(scaled + 0.5))
    else:
        q = -int(np.floor(-scaled + 0.5))

    if weight_bits == 8:
        return max(-127, min(127, q))
    if weight_bits == 4:
        return max(-7, min(7, q))
    if weight_bits == 2:
        if q > 0:
            return 1
        if q < 0:
            return -1
        return 0
    raise ValueError(f"Unsupported weight_bits={weight_bits}")


def quantize_weights_array(
    w_norm: np.ndarray,
    weight_unit: int,
    weight_bits: int,
    voltage_unit: int = 4096,
) -> np.ndarray:
    """Vectorized weight quantization matching quantize_weight()."""
    if weight_unit <= 0:
        raise ValueError(f"weight_unit must be positive, got {weight_unit}")
    scaled = np.asarray(w_norm, dtype=np.float64) * (float(voltage_unit) / float(weight_unit))
    q = np.where(scaled >= 0.0, np.floor(scaled + 0.5), -np.floor(-scaled + 0.5)).astype(np.int64)
    if weight_bits == 8:
        return np.clip(q, -127, 127).astype(np.int8)
    if weight_bits == 4:
        return np.clip(q, -7, 7).astype(np.int8)
    if weight_bits == 2:
        return np.sign(q).astype(np.int8)
    raise ValueError(f"Unsupported weight_bits={weight_bits}")


def pack_weights(weights: np.ndarray, weight_bits: int) -> bytes:
    """Pack quantized weights into Spec 13.1 binary encoding."""
    w = np.asarray(weights, dtype=np.int16)
    m = len(w)
    if weight_bits == 8:
        if np.any((w < -127) | (w > 127)):
            raise ValueError("INT8 weight out of range [-127, 127] (-128 is reserved)")
        return w.astype(np.int8).tobytes()

    if weight_bits == 4:
        if np.any((w < -7) | (w > 7)):
            raise ValueError("INT4 weight out of range [-7, 7] (-8 is reserved)")
        n_bytes = (m + 1) // 2
        out = bytearray(n_bytes)
        u = (w & 0x0F).astype(np.uint8)
        even = u[0::2]
        out_arr = even.copy()
        odd = u[1::2]
        if len(odd) < len(out_arr):
            out_arr[: len(odd)] |= (odd << 4)
        else:
            out_arr |= (odd << 4)
        return bytes(out_arr)

    if weight_bits == 2:
        if np.any((w < -1) | (w > 1)):
            raise ValueError("INT2 ternary weight out of range {-1, 0, +1}")
        codes = np.zeros(m, dtype=np.uint8)
        codes[w == 1] = 0b01
        codes[w == -1] = 0b10
        n_bytes = (m + 3) // 4
        padded = np.zeros(n_bytes * 4, dtype=np.uint8)
        padded[:m] = codes
        reshaped = padded.reshape(n_bytes, 4)
        packed = (
            reshaped[:, 0]
            | (reshaped[:, 1] << 2)
            | (reshaped[:, 2] << 4)
            | (reshaped[:, 3] << 6)
        )
        return packed.tobytes()

    raise ValueError(f"Unsupported weight_bits={weight_bits}")


def unpack_weights(data: bytes, edge_count: int, weight_bits: int) -> np.ndarray:
    """Unpack binary weights per Spec 13.1, rejecting reserved codes."""
    expected_len = (edge_count * weight_bits + 7) // 8
    if len(data) != expected_len:
        raise ValueError(f"Expected {expected_len} weight bytes for M={edge_count}, got {len(data)}")

    raw = np.frombuffer(data, dtype=np.uint8)
    if weight_bits == 8:
        w = raw.view(np.int8).astype(np.int16)
        if np.any(w == -128):
            raise ValueError("Reserved INT8 code -128 encountered")
        return w

    if weight_bits == 4:
        low = (raw & 0x0F).astype(np.int16)
        high = ((raw >> 4) & 0x0F).astype(np.int16)
        interleaved = np.empty(len(raw) * 2, dtype=np.int16)
        interleaved[0::2] = low
        interleaved[1::2] = high
        if edge_count % 2 == 1 and interleaved[edge_count] != 0:
            raise ValueError("Non-zero padding nibble in odd INT4 weight stream")
        nibbles = interleaved[:edge_count]
        signed = np.where(nibbles >= 8, nibbles - 16, nibbles)
        if np.any(signed == -8):
            raise ValueError("Reserved INT4 code -8 encountered")
        return signed

    if weight_bits == 2:
        c0 = raw & 0x03
        c1 = (raw >> 2) & 0x03
        c2 = (raw >> 4) & 0x03
        c3 = (raw >> 6) & 0x03
        interleaved = np.empty(len(raw) * 4, dtype=np.uint8)
        interleaved[0::4] = c0
        interleaved[1::4] = c1
        interleaved[2::4] = c2
        interleaved[3::4] = c3
        if edge_count < len(interleaved) and np.any(interleaved[edge_count:] != 0):
            raise ValueError("Non-zero padding bits in INT2 weight stream")
        codes = interleaved[:edge_count]
        if np.any(codes == 3):
            raise ValueError("Reserved INT2 code 0b11 encountered")
        out = np.zeros(edge_count, dtype=np.int16)
        out[codes == 1] = 1
        out[codes == 2] = -1
        return out

    raise ValueError(f"Unsupported weight_bits={weight_bits}")


def pack_bitmap(bits: np.ndarray) -> bytes:
    """Pack boolean/0-1 vector into LSB-first bitmap bytes."""
    b = np.asarray(bits, dtype=np.uint8)
    if b.ndim != 1:
        raise ValueError("Bitmap input must be 1D")
    return np.packbits(b != 0, bitorder="little").tobytes()


def unpack_bitmap(data: bytes, n_bits: int) -> np.ndarray:
    """Unpack LSB-first bitmap bytes into uint8 0/1 array of length n_bits."""
    expected = (n_bits + 7) // 8
    if len(data) != expected:
        raise ValueError(f"Expected {expected} bitmap bytes, got {len(data)}")
    if n_bits == 0:
        return np.zeros(0, dtype=np.uint8)
    raw = np.frombuffer(data, dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")
    if len(bits) > n_bits and np.any(bits[n_bits:] != 0):
        raise ValueError("Unused trailing bitmap padding bits must be zero")
    return bits[:n_bits].astype(np.uint8)
