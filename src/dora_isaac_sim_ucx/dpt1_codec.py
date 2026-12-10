# SPDX-License-Identifier: Apache-2.0
"""Binary ``DPT1`` wire codec compatible with ``dora-pose-tree-wire`` v1.

Layout (little-endian, ``#[repr(C)]``):
  - ``TfPacketHeader`` (16 bytes): ``<4sHHII``
    - ``magic = b"DPT1"``
    - ``version = 1``
    - ``kind``: ``1`` (DynamicBatch), ``2`` (StaticBatch), ``3`` (FrameManifest), ``4`` (RemoveEdgeBatch)
    - ``count``: number of fixed-size records following the header
    - ``reserved = 0``
  - ``TfWireSample`` (80 bytes): ``<QQq3d4d``
    - ``parent_key: u64`` (FNV-1a 64-bit of UTF-8 frame name)
    - ``child_key: u64``
    - ``stamp_ns: i64`` (0 for static transforms)
    - ``translation: [f64; 3]`` (x, y, z in meters)
    - ``rotation: [f64; 4]`` (unit quaternion ``[qx, qy, qz, qw]``)
  - ``TfFrameEntry`` (80 bytes): ``<QII64s``
    - ``key: u64``
    - ``name_len: u32`` (1..=64)
    - ``reserved: u32 = 0``
    - ``name_utf8: [u8; 64]`` (zero-padded UTF-8, no interior NULs)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Iterable, Sequence, Tuple

DPT1_MAGIC: bytes = b"DPT1"
DPT1_VERSION: int = 1
MAX_FRAME_NAME_LEN: int = 64

KIND_DYNAMIC_BATCH: int = 1
KIND_STATIC_BATCH: int = 2
KIND_FRAME_MANIFEST: int = 3
KIND_REMOVE_EDGE_BATCH: int = 4

_HEADER_STRUCT = struct.Struct("<4sHHII")
_SAMPLE_STRUCT = struct.Struct("<QQq3d4d")
_MANIFEST_STRUCT = struct.Struct("<QII64s")
_REMOVE_STRUCT = struct.Struct("<QQ")

assert _HEADER_STRUCT.size == 16
assert _SAMPLE_STRUCT.size == 80
assert _MANIFEST_STRUCT.size == 80
assert _REMOVE_STRUCT.size == 16


class Dpt1DecodeError(ValueError):
    """Raised when a ``DPT1`` packet is malformed."""


def fnv1a_64(name: str) -> int:
    """Compute FNV-1a 64-bit hash matching ``dora_pose_tree::FrameKey::from_name``."""
    h = 0xCBF29CE484222325
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def normalize_quat_xyzw(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float, float]:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError(f"Non-normalizable quaternion: {(qx, qy, qz, qw)}")
    return (qx / n, qy / n, qz / n, qw / n)


@dataclass(frozen=True)
class Dpt1Sample:
    parent_key: int
    child_key: int
    stamp_ns: int
    translation: Tuple[float, float, float]
    rotation_xyzw: Tuple[float, float, float, float]

    @classmethod
    def from_names(
        cls,
        parent: str,
        child: str,
        stamp_ns: int,
        translation: Sequence[float],
        rotation_xyzw: Sequence[float],
    ) -> "Dpt1Sample":
        if len(translation) != 3 or len(rotation_xyzw) != 4:
            raise ValueError("translation must have 3 floats and rotation_xyzw must have 4 floats")
        tx, ty, tz = (float(translation[0]), float(translation[1]), float(translation[2]))
        if not all(math.isfinite(v) for v in (tx, ty, tz)):
            raise ValueError("Non-finite translation")
        q = normalize_quat_xyzw(
            float(rotation_xyzw[0]),
            float(rotation_xyzw[1]),
            float(rotation_xyzw[2]),
            float(rotation_xyzw[3]),
        )
        return cls(
            parent_key=fnv1a_64(parent),
            child_key=fnv1a_64(child),
            stamp_ns=int(stamp_ns),
            translation=(tx, ty, tz),
            rotation_xyzw=q,
        )


def encode_frame_manifest(frame_names: Iterable[str]) -> bytes:
    """Encode a ``DPT1`` ``FrameManifest`` packet mapping frame names to FNV-1a 64-bit keys."""
    names = list(dict.fromkeys(frame_names))
    out = bytearray(_HEADER_STRUCT.size + len(names) * _MANIFEST_STRUCT.size)
    _HEADER_STRUCT.pack_into(out, 0, DPT1_MAGIC, DPT1_VERSION, KIND_FRAME_MANIFEST, len(names), 0)
    offset = _HEADER_STRUCT.size
    for name in names:
        raw = name.encode("utf-8")
        if not raw or len(raw) > MAX_FRAME_NAME_LEN or b"\x00" in raw:
            raise ValueError(f"Invalid DPT1 frame name: {name!r}")
        padded = raw + b"\x00" * (MAX_FRAME_NAME_LEN - len(raw))
        _MANIFEST_STRUCT.pack_into(out, offset, fnv1a_64(name), len(raw), 0, padded)
        offset += _MANIFEST_STRUCT.size
    return bytes(out)


def encode_tf_batch(samples: Sequence[Dpt1Sample], *, static: bool = False) -> bytes:
    """Encode a ``DPT1`` ``DynamicBatch`` (``static=False``) or ``StaticBatch`` (``static=True``)."""
    kind = KIND_STATIC_BATCH if static else KIND_DYNAMIC_BATCH
    out = bytearray(_HEADER_STRUCT.size + len(samples) * _SAMPLE_STRUCT.size)
    _HEADER_STRUCT.pack_into(out, 0, DPT1_MAGIC, DPT1_VERSION, kind, len(samples), 0)
    offset = _HEADER_STRUCT.size
    for s in samples:
        stamp = 0 if static else int(s.stamp_ns)
        tx, ty, tz = s.translation
        qx, qy, qz, qw = s.rotation_xyzw
        _SAMPLE_STRUCT.pack_into(
            out, offset, s.parent_key, s.child_key, stamp, tx, ty, tz, qx, qy, qz, qw
        )
        offset += _SAMPLE_STRUCT.size
    return bytes(out)


def decode_dpt1_packet(buf: bytes | bytearray | memoryview) -> Tuple[int, list]:
    """Decode any ``DPT1`` packet into ``(kind, records)``."""
    mv = memoryview(buf)
    if len(mv) < _HEADER_STRUCT.size:
        raise Dpt1DecodeError(f"Truncated DPT1 header: {len(mv)} bytes")
    magic, version, kind, count, reserved = _HEADER_STRUCT.unpack_from(mv, 0)
    if magic != DPT1_MAGIC:
        raise Dpt1DecodeError(f"Bad DPT1 magic: {magic!r}")
    if version != DPT1_VERSION:
        raise Dpt1DecodeError(f"Unsupported DPT1 version: {version}")
    if reserved != 0:
        raise Dpt1DecodeError(f"Non-zero DPT1 reserved field: {reserved}")

    payload = mv[_HEADER_STRUCT.size :]
    if kind in (KIND_DYNAMIC_BATCH, KIND_STATIC_BATCH):
        expected = count * _SAMPLE_STRUCT.size
        if len(payload) != expected:
            raise Dpt1DecodeError(f"DPT1 sample payload mismatch: got {len(payload)}, expected {expected}")
        samples = []
        for i in range(count):
            pk, ck, stamp, tx, ty, tz, qx, qy, qz, qw = _SAMPLE_STRUCT.unpack_from(
                payload, i * _SAMPLE_STRUCT.size
            )
            samples.append(
                Dpt1Sample(
                    parent_key=pk,
                    child_key=ck,
                    stamp_ns=stamp,
                    translation=(tx, ty, tz),
                    rotation_xyzw=(qx, qy, qz, qw),
                )
            )
        return kind, samples

    if kind == KIND_FRAME_MANIFEST:
        expected = count * _MANIFEST_STRUCT.size
        if len(payload) != expected:
            raise Dpt1DecodeError(f"DPT1 manifest payload mismatch: got {len(payload)}, expected {expected}")
        entries = []
        for i in range(count):
            key, name_len, entry_res, raw_name = _MANIFEST_STRUCT.unpack_from(
                payload, i * _MANIFEST_STRUCT.size
            )
            if entry_res != 0 or name_len == 0 or name_len > MAX_FRAME_NAME_LEN:
                raise Dpt1DecodeError(f"Invalid DPT1 manifest entry {i}: len={name_len}, res={entry_res}")
            name = raw_name[:name_len].decode("utf-8")
            if fnv1a_64(name) != key:
                raise Dpt1DecodeError(f"DPT1 key mismatch for {name!r}")
            entries.append((key, name))
        return kind, entries

    if kind == KIND_REMOVE_EDGE_BATCH:
        expected = count * _REMOVE_STRUCT.size
        if len(payload) != expected:
            raise Dpt1DecodeError(f"DPT1 remove payload mismatch: got {len(payload)}, expected {expected}")
        edges = [
            _REMOVE_STRUCT.unpack_from(payload, i * _REMOVE_STRUCT.size) for i in range(count)
        ]
        return kind, edges

    raise Dpt1DecodeError(f"Unknown DPT1 packet kind: {kind}")
