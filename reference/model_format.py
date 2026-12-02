"""Reader, writer, and strict validator for the ShrikeFly v1 (.sfly) model binary format."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from reference.fixed_point import pack_bitmap, pack_weights, unpack_bitmap, unpack_weights
from reference.sensory import (
    ABSENT_ANGLE_CDEG,
    VALID_FLAGS_MASK,
    VALID_INPUT_KINDS,
    SensoryEntry,
)

SFLY_MAGIC = b"SFLY"
SFLY_FORMAT_VERSION = 1
HEADER_SIZE = 32
DIR_ENTRY_SIZE = 16

SEC_ROW_PTR = 1
SEC_COL_IDX = 2
SEC_WEIGHTS = 3
SEC_CLUSTER_IDS = 4
SEC_PARAM_CLASS_IDS = 5
SEC_PARAM_RECORDS = 6
SEC_SENSORY_IDS = 7
SEC_SENSORY_TABLE = 8
SEC_GROUP_MASKS = 9
SEC_CLUSTER_META = 10  # Optional readout metadata extension

MANDATORY_SECTIONS = {
    SEC_ROW_PTR,
    SEC_COL_IDX,
    SEC_WEIGHTS,
    SEC_CLUSTER_IDS,
    SEC_PARAM_CLASS_IDS,
    SEC_PARAM_RECORDS,
    SEC_SENSORY_IDS,
    SEC_SENSORY_TABLE,
}


@dataclass(frozen=True)
class ParameterClass:
    alpha_q15: int
    threshold: int
    lower_bound: int
    refractory_steps: int


@dataclass(frozen=True)
class ClusterMeta:
    role: int  # 0=other, 1=epg, 2=pen, 3=delta7, 4=pfl_l, 5=pfl_r, 6=lplc2, 7=gf
    side: int  # 0=center/unknown, 1=left, 2=right
    preferred_angle_cdeg: int
    neuron_count: int


@dataclass
class CompiledModel:
    weight_bits: int
    voltage_bits: int
    timestep_us: int
    weight_unit: int
    cluster_count: int
    param_class_count: int
    row_ptr: np.ndarray          # uint32[N+1]
    col_idx: np.ndarray          # uint16[M]
    weights: np.ndarray          # int16[M] (decoded quantized values)
    cluster_ids: np.ndarray      # uint8[N]
    param_class_ids: np.ndarray  # uint8[N]
    param_records: List[ParameterClass]
    sensory_ids: np.ndarray      # uint8[N], 255 = no direct input
    sensory_table: List[SensoryEntry]
    group_masks: Dict[int, np.ndarray] = field(default_factory=dict)  # group_id -> uint8[N] 0/1
    cluster_meta: List[ClusterMeta] = field(default_factory=list)

    @property
    def n_neurons(self) -> int:
        return int(len(self.cluster_ids))

    @property
    def n_edges(self) -> int:
        return int(len(self.col_idx))


def crc32_hdlc(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _align4(n: int) -> int:
    return (n + 3) & ~3


def validate_model_invariants(model: CompiledModel) -> None:
    """Validate CSR, bounds, parameter classes, sensory mappings, and int32 accumulator safety."""
    n = model.n_neurons
    m = model.n_edges
    if n <= 0 or n > 65536:
        raise ValueError(f"N={n} must be in [1, 65536]")
    if model.weight_bits not in (8, 4, 2):
        raise ValueError(f"Invalid weight_bits={model.weight_bits}")
    if model.voltage_bits not in (16, 8):
        raise ValueError(f"Invalid voltage_bits={model.voltage_bits}")
    if model.timestep_us <= 0:
        raise ValueError(f"timestep_us must be positive, got {model.timestep_us}")
    if model.weight_unit <= 0:
        raise ValueError(f"weight_unit must be positive, got {model.weight_unit}")
    if not (1 <= model.cluster_count <= 256):
        raise ValueError(f"cluster_count={model.cluster_count} out of [1, 256]")
    if not (1 <= model.param_class_count <= 256):
        raise ValueError(f"param_class_count={model.param_class_count} out of [1, 256]")

    if model.row_ptr.shape != (n + 1,):
        raise ValueError("row_ptr shape mismatch")
    if model.col_idx.shape != (m,) or model.weights.shape != (m,):
        raise ValueError("col_idx/weights shape mismatch")
    if model.param_class_ids.shape != (n,) or model.sensory_ids.shape != (n,):
        raise ValueError("per-neuron ID array shape mismatch")

    rp = model.row_ptr.astype(np.int64)
    if rp[0] != 0 or rp[n] != m:
        raise ValueError(f"CSR endpoints invalid: row_ptr[0]={rp[0]}, row_ptr[N]={rp[n]}, M={m}")
    if np.any(np.diff(rp) < 0):
        raise ValueError("row_ptr is not monotonically nondecreasing")
    if m > 0 and (np.any(model.col_idx < 0) or np.any(model.col_idx >= n)):
        raise ValueError("col_idx destination out of [0, N)")

    # Verify per-row sorted destinations and no duplicates
    for u in range(n):
        s, e = int(rp[u]), int(rp[u + 1])
        if e - s > 1:
            dst = model.col_idx[s:e]
            if np.any(np.diff(dst.astype(np.int32)) <= 0):
                raise ValueError(f"Row {u} destination indices are not strictly increasing")

    if np.any(model.cluster_ids >= model.cluster_count):
        raise ValueError("cluster_ids exceeds cluster_count")
    if np.any(model.param_class_ids >= model.param_class_count):
        raise ValueError("param_class_ids exceeds param_class_count")
    if len(model.param_records) != model.param_class_count:
        raise ValueError("param_records count mismatch")

    for idx, p in enumerate(model.param_records):
        if not (0 <= p.alpha_q15 <= 32768):
            raise ValueError(f"param[{idx}].alpha_q15={p.alpha_q15} out of [0, 32768]")
        if p.threshold <= 0:
            raise ValueError(f"param[{idx}].threshold={p.threshold} must be > 0")
        if p.lower_bound >= p.threshold:
            raise ValueError(f"param[{idx}].lower_bound >= threshold")
        v_min, v_max = (-128, 127) if model.voltage_bits == 8 else (-32768, 32767)
        if p.lower_bound < v_min or p.threshold > v_max:
            raise ValueError(
                f"param[{idx}] bounds [{p.lower_bound}, {p.threshold}] exceed int{model.voltage_bits}"
            )
        if not (0 <= p.refractory_steps <= 255):
            raise ValueError(f"param[{idx}].refractory_steps out of uint8 range")

    if len(model.sensory_table) > 255:
        raise ValueError("sensory_table exceeds 255 entries")
    valid_s = (model.sensory_ids == 255) | (model.sensory_ids < len(model.sensory_table))
    if not np.all(valid_s):
        raise ValueError("sensory_ids references out-of-range sensory_table entry")
    for idx, se in enumerate(model.sensory_table):
        if se.input_kind not in VALID_INPUT_KINDS:
            raise ValueError(f"sensory_table[{idx}] unsupported input_kind={se.input_kind}")
        if se.flags & ~VALID_FLAGS_MASK:
            raise ValueError(f"sensory_table[{idx}] invalid flags=0x{se.flags:02x}")
        if se.preferred_angle_cdeg != ABSENT_ANGLE_CDEG and not (-18000 <= se.preferred_angle_cdeg <= 17999):
            raise ValueError(f"sensory_table[{idx}] preferred_angle_cdeg out of range")

    # Quantized weight range & accumulator int32 overflow safety check (Spec 5.2)
    max_q = {8: 127, 4: 7, 2: 1}[model.weight_bits]
    if m > 0:
        if np.any(model.weights < -max_q) or np.any(model.weights > max_q):
            raise ValueError(f"Quantized weight exceeds [-{max_q}, {max_q}]")
        abs_in = np.zeros(n, dtype=np.int64)
        np.add.at(abs_in, model.col_idx, np.abs(model.weights.astype(np.int64)))
        if np.any(abs_in > 0x7FFFFFFF):
            raise ValueError("Incoming absolute weight sum can overflow int32 accumulator")
        # Also verify candidate int64/int32 bounds
        max_candidate = int(np.max(abs_in)) * model.weight_unit + 32768 + 32768
        if max_candidate > (1 << 62):
            raise ValueError("Candidate voltage exceeds safe int64 range")

    for gid, mask in model.group_masks.items():
        if not (0 <= gid <= 65535):
            raise ValueError(f"Invalid group_id {gid}")
        if mask.shape != (n,):
            raise ValueError(f"Group mask {gid} length mismatch")

    if model.cluster_meta and len(model.cluster_meta) != model.cluster_count:
        raise ValueError("cluster_meta length does not match cluster_count")


def serialize_sfly(model: CompiledModel) -> Tuple[bytes, str]:
    """Serialize CompiledModel into Spec 13.1 .sfly bytes and return (bytes, sha256_hex)."""
    validate_model_invariants(model)
    n = model.n_neurons
    m = model.n_edges

    sections: List[Tuple[int, bytes]] = [
        (SEC_ROW_PTR, np.asarray(model.row_ptr, dtype="<u4").tobytes()),
        (SEC_COL_IDX, np.asarray(model.col_idx, dtype="<u2").tobytes()),
        (SEC_WEIGHTS, pack_weights(model.weights, model.weight_bits)),
        (SEC_CLUSTER_IDS, np.asarray(model.cluster_ids, dtype=np.uint8).tobytes()),
        (SEC_PARAM_CLASS_IDS, np.asarray(model.param_class_ids, dtype=np.uint8).tobytes()),
        (
            SEC_PARAM_RECORDS,
            b"".join(
                struct.pack("<HhhBB", p.alpha_q15, p.threshold, p.lower_bound, p.refractory_steps, 0)
                for p in model.param_records
            ),
        ),
        (SEC_SENSORY_IDS, np.asarray(model.sensory_ids, dtype=np.uint8).tobytes()),
        (
            SEC_SENSORY_TABLE,
            struct.pack("<H", len(model.sensory_table))
            + b"".join(
                struct.pack("<BBhhh", s.input_kind, s.flags, s.preferred_angle_cdeg, s.gain, s.bias)
                for s in model.sensory_table
            ),
        ),
    ]

    if model.group_masks:
        mask_chunks = [struct.pack("<H", len(model.group_masks))]
        for gid in sorted(model.group_masks.keys()):
            mask_chunks.append(struct.pack("<H", gid))
            mask_chunks.append(pack_bitmap(model.group_masks[gid]))
        sections.append((SEC_GROUP_MASKS, b"".join(mask_chunks)))

    if model.cluster_meta:
        meta_bytes = b"".join(
            struct.pack("<BBhI", cm.role, cm.side, cm.preferred_angle_cdeg, cm.neuron_count)
            for cm in model.cluster_meta
        )
        sections.append((SEC_CLUSTER_META, meta_bytes))

    s_count = len(sections)
    header = struct.pack(
        "<4sHBBIIIIHHI",
        SFLY_MAGIC,
        SFLY_FORMAT_VERSION,
        model.weight_bits,
        model.voltage_bits,
        n,
        m,
        model.timestep_us,
        model.weight_unit,
        model.cluster_count,
        model.param_class_count,
        s_count,
    )
    assert len(header) == HEADER_SIZE

    cursor = _align4(HEADER_SIZE + s_count * DIR_ENTRY_SIZE)
    dir_entries = bytearray()
    body = bytearray(b"\x00" * (cursor - (HEADER_SIZE + s_count * DIR_ENTRY_SIZE)))

    for sec_type, sec_bytes in sections:
        offset = cursor
        length = len(sec_bytes)
        sec_crc = crc32_hdlc(sec_bytes)
        dir_entries.extend(struct.pack("<HHIII", sec_type, 0, offset, length, sec_crc))
        body.extend(sec_bytes)
        pad = _align4(length) - length
        if pad:
            body.extend(b"\x00" * pad)
        cursor += length + pad

    payload_no_crc = header + bytes(dir_entries) + bytes(body)
    file_crc = crc32_hdlc(payload_no_crc)
    full_bytes = payload_no_crc + struct.pack("<I", file_crc)
    sha256_hex = hashlib.sha256(full_bytes).hexdigest()
    return full_bytes, sha256_hex


def parse_sfly(data: bytes) -> CompiledModel:
    """Parse and strictly validate a .sfly binary image."""
    if len(data) < HEADER_SIZE + 4:
        raise ValueError("File too small to be a valid .sfly image")

    expected_file_crc = struct.unpack_from("<I", data, len(data) - 4)[0]
    actual_file_crc = crc32_hdlc(data[:-4])
    if expected_file_crc != actual_file_crc:
        raise ValueError(
            f"File CRC32 mismatch: expected 0x{expected_file_crc:08x}, got 0x{actual_file_crc:08x}"
        )

    (
        magic,
        version,
        weight_bits,
        voltage_bits,
        n,
        m,
        timestep_us,
        weight_unit,
        cluster_count,
        param_class_count,
        section_count,
    ) = struct.unpack_from("<4sHBBIIIIHHI", data, 0)

    if magic != SFLY_MAGIC:
        raise ValueError(f"Invalid magic {magic!r}")
    if version != SFLY_FORMAT_VERSION:
        raise ValueError(f"Unsupported format_version={version}")
    if section_count > 64:
        raise ValueError(f"Excessive section_count={section_count}")

    dir_end = HEADER_SIZE + section_count * DIR_ENTRY_SIZE
    if dir_end > len(data) - 4:
        raise ValueError("Directory extends beyond file")

    seen_sections: set[int] = set()
    ranges: List[Tuple[int, int]] = []
    section_blobs: Dict[int, bytes] = {}

    for i in range(section_count):
        off = HEADER_SIZE + i * DIR_ENTRY_SIZE
        sec_type, reserved, sec_offset, sec_len, sec_crc = struct.unpack_from("<HHIII", data, off)
        if reserved != 0:
            raise ValueError(f"Directory entry {i} non-zero reserved={reserved}")
        if sec_type in seen_sections:
            raise ValueError(f"Duplicate section_type={sec_type}")
        seen_sections.add(sec_type)
        if sec_offset % 4 != 0:
            raise ValueError(f"Section {sec_type} offset {sec_offset} is not 4-byte aligned")
        if sec_offset < dir_end or sec_offset > len(data) - 4:
            raise ValueError(f"Section {sec_type} offset out of bounds")
        if sec_len > (len(data) - 4) - sec_offset:
            raise ValueError(f"Section {sec_type} length overflows file bounds")
        end = sec_offset + sec_len
        for r_s, r_e in ranges:
            if not (end <= r_s or sec_offset >= r_e):
                raise ValueError(f"Section {sec_type} overlaps another section")
        ranges.append((sec_offset, end))
        blob = data[sec_offset:end]
        if crc32_hdlc(blob) != sec_crc:
            raise ValueError(f"Section {sec_type} CRC32 mismatch")
        section_blobs[sec_type] = blob

    missing = MANDATORY_SECTIONS - seen_sections
    if missing:
        raise ValueError(f"Missing mandatory sections: {sorted(missing)}")

    # Decode exact sizes
    if len(section_blobs[SEC_ROW_PTR]) != 4 * (n + 1):
        raise ValueError("SEC_ROW_PTR byte length mismatch")
    row_ptr = np.frombuffer(section_blobs[SEC_ROW_PTR], dtype="<u4").astype(np.uint32).copy()

    if len(section_blobs[SEC_COL_IDX]) != 2 * m:
        raise ValueError("SEC_COL_IDX byte length mismatch")
    col_idx = np.frombuffer(section_blobs[SEC_COL_IDX], dtype="<u2").astype(np.uint16).copy()

    weights = unpack_weights(section_blobs[SEC_WEIGHTS], m, weight_bits)

    if len(section_blobs[SEC_CLUSTER_IDS]) != n:
        raise ValueError("SEC_CLUSTER_IDS length mismatch")
    cluster_ids = np.frombuffer(section_blobs[SEC_CLUSTER_IDS], dtype=np.uint8).copy()

    if len(section_blobs[SEC_PARAM_CLASS_IDS]) != n:
        raise ValueError("SEC_PARAM_CLASS_IDS length mismatch")
    param_class_ids = np.frombuffer(section_blobs[SEC_PARAM_CLASS_IDS], dtype=np.uint8).copy()

    p_blob = section_blobs[SEC_PARAM_RECORDS]
    if len(p_blob) != param_class_count * 8:
        raise ValueError("SEC_PARAM_RECORDS length mismatch")
    param_records = []
    for i in range(param_class_count):
        alpha_q15, threshold, lower_bound, refr, res = struct.unpack_from("<HhhBB", p_blob, i * 8)
        if res != 0:
            raise ValueError("Non-zero reserved byte in parameter record")
        param_records.append(ParameterClass(alpha_q15, threshold, lower_bound, refr))

    if len(section_blobs[SEC_SENSORY_IDS]) != n:
        raise ValueError("SEC_SENSORY_IDS length mismatch")
    sensory_ids = np.frombuffer(section_blobs[SEC_SENSORY_IDS], dtype=np.uint8).copy()

    s_blob = section_blobs[SEC_SENSORY_TABLE]
    if len(s_blob) < 2:
        raise ValueError("SEC_SENSORY_TABLE truncated")
    s_count = struct.unpack_from("<H", s_blob, 0)[0]
    if len(s_blob) != 2 + s_count * 8:
        raise ValueError("SEC_SENSORY_TABLE length mismatch")
    sensory_table = []
    for i in range(s_count):
        kind, flags, pref_cdeg, gain, bias = struct.unpack_from("<BBhhh", s_blob, 2 + i * 8)
        sensory_table.append(SensoryEntry(kind, flags, pref_cdeg, gain, bias))

    group_masks: Dict[int, np.ndarray] = {}
    if SEC_GROUP_MASKS in section_blobs:
        g_blob = section_blobs[SEC_GROUP_MASKS]
        if len(g_blob) < 2:
            raise ValueError("SEC_GROUP_MASKS truncated")
        g_count = struct.unpack_from("<H", g_blob, 0)[0]
        mask_bytes = (n + 7) // 8
        expected_len = 2 + g_count * (2 + mask_bytes)
        if len(g_blob) != expected_len:
            raise ValueError("SEC_GROUP_MASKS length mismatch")
        cursor = 2
        for _ in range(g_count):
            gid = struct.unpack_from("<H", g_blob, cursor)[0]
            cursor += 2
            mask = unpack_bitmap(g_blob[cursor : cursor + mask_bytes], n)
            cursor += mask_bytes
            if gid in group_masks:
                raise ValueError(f"Duplicate group_id={gid}")
            group_masks[gid] = mask

    cluster_meta: List[ClusterMeta] = []
    if SEC_CLUSTER_META in section_blobs:
        cm_blob = section_blobs[SEC_CLUSTER_META]
        if len(cm_blob) != cluster_count * 8:
            raise ValueError("SEC_CLUSTER_META length mismatch")
        for i in range(cluster_count):
            role, side, pref_cdeg, cnt = struct.unpack_from("<BBhI", cm_blob, i * 8)
            cluster_meta.append(ClusterMeta(role, side, pref_cdeg, cnt))

    model = CompiledModel(
        weight_bits=weight_bits,
        voltage_bits=voltage_bits,
        timestep_us=timestep_us,
        weight_unit=weight_unit,
        cluster_count=cluster_count,
        param_class_count=param_class_count,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        cluster_ids=cluster_ids,
        param_class_ids=param_class_ids,
        param_records=param_records,
        sensory_ids=sensory_ids,
        sensory_table=sensory_table,
        group_masks=group_masks,
        cluster_meta=cluster_meta,
    )
    validate_model_invariants(model)
    return model
