# SPDX-License-Identifier: Apache-2.0
"""Zero-Holoscan FlatBuffers wire codec for Isaac Sim 6.2+ UCX nodes.

Implements exact byte-compatible encoding/decoding for the five stock
``isaacsim.ucx.nodes`` wire schemas:
  - ``isaac.JointState``   (tag ``0xe2e1a077``)
  - ``isaac.JointCommand`` (tag ``0x3ad708d3``, FlatBuffers file_id ``"IJCM"``)
  - ``isaac.Time``         (tag ``0xb1ebcedf``)
  - ``isaac.Image``        (tag ``0x1018c86b``, 2-stage: metadata FBS + raw tensor)
  - ``holoscan.schema.Imu`` (tag ``0x59efb15f``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import flatbuffers
import flatbuffers.number_types as N
from flatbuffers.table import Table
import numpy as np


def fnv1a_32(name: str) -> int:
    """FNV-1a 32-bit hash matching Isaac Sim's ``isaacsim.ucx.core`` UCX tag convention."""
    h = 0x811C9DC5
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


# Canonical UCX tags verified against Isaac Sim 6.2.0.1 & isaac-os v0.11.0.
TAG_JOINT_STATE: int = 0xE2E1A077
TAG_JOINT_COMMAND: int = 0x3AD708D3
TAG_TIME: int = 0xB1EBCEDF
TAG_IMAGE: int = 0x1018C86B
TAG_IMAGE_WRIST: int = fnv1a_32("isaac.Image.wrist")
TAG_IMU: int = 0x59EFB15F
TAG_ODOMETRY: int = fnv1a_32("isaac.Odometry")

JOINT_COMMAND_FILE_ID: bytes = b"IJCM"

# holoscan.schema.DLDataTypeCode
DL_INT = 0
DL_UINT = 1
DL_FLOAT = 2
DL_BFLOAT = 4

# holoscan.schema.DLDeviceType
DL_UNKNOWN = 0
DL_CPU = 1
DL_CUDA = 2
DL_CUDA_HOST = 3
DL_CUDA_MANAGED = 13

# holoscan.schema.ImageEncoding
IMAGE_ENCODING_NAMES = {
    0: "custom",
    1: "rgb8",
    2: "rgba8",
    3: "bgr8",
    4: "bgra8",
    5: "r8_g8_b8",
    6: "b8_g8_r8",
    7: "mono8",
    8: "mono16",
    9: "mono32",
    10: "mono32f",
}

IMAGE_ENCODING_CHANNELS_BPP = {
    1: (3, 1),  # rgb8
    2: (4, 1),  # rgba8
    3: (3, 1),  # bgr8
    4: (4, 1),  # bgra8
    5: (3, 1),  # r8_g8_b8
    6: (3, 1),  # b8_g8_r8
    7: (1, 1),  # mono8
    8: (1, 2),  # mono16
    9: (1, 4),  # mono32
    10: (1, 4),  # mono32f
}


class WireDecodeError(ValueError):
    """Raised when an incoming FlatBuffers wire payload is malformed or incompatible."""


@dataclass(frozen=True)
class WireJointState:
    timestamp_ns: int
    frame_id: str
    names: Tuple[str, ...]
    position: np.ndarray  # float32 (N,)
    velocity: np.ndarray  # float32 (N,)
    effort: np.ndarray  # float32 (0,) or (N,)


@dataclass(frozen=True)
class WireJointCommand:
    timestamp_ns: int
    frame_id: str
    names: Tuple[str, ...]
    position: np.ndarray  # float32 (N,)
    velocity: np.ndarray  # float32 (N,)
    effort: np.ndarray  # float32 (N,)
    kp: Optional[np.ndarray] = None
    kd: Optional[np.ndarray] = None


@dataclass(frozen=True)
class WireTime:
    time_ns: int
    acqtime_ns: int = 0


@dataclass(frozen=True)
class WireTensorMeta:
    shape: Tuple[int, ...]
    dtype_code: int
    dtype_bits: int
    dtype_lanes: int
    device_type: int
    device_id: int
    ndim: int
    inline_bytes: int

    @property
    def nbytes(self) -> int:
        if not self.shape:
            return 0
        elems = 1
        for d in self.shape:
            if d < 0:
                return 0
            elems *= d
        return elems * (self.dtype_bits // 8)


@dataclass(frozen=True)
class WireImageMeta:
    timestamp_ns: int
    frame_id: str
    width: int
    height: int
    encoding_id: int
    encoding: str
    tensor: Optional[WireTensorMeta]

    @property
    def expected_bytes(self) -> int:
        if self.tensor is not None and self.tensor.nbytes > 0:
            return self.tensor.nbytes
        ch, bpp = IMAGE_ENCODING_CHANNELS_BPP.get(self.encoding_id, (3, 1))
        return max(0, self.width) * max(0, self.height) * ch * bpp


@dataclass(frozen=True)
class WireOdometry:
    timestamp_ns: int
    frame_id: str
    position: np.ndarray  # float32 (3,) x,y,z relative to start
    orientation_wxyz: np.ndarray  # float32 (4,) w,x,y,z as encoded by OgnUCXPublishOdometry
    linear_velocity: np.ndarray  # float32 (3,) x,y,z body frame
    angular_velocity: np.ndarray  # float32 (3,) x,y,z body frame

    @property
    def orientation_xyzw(self) -> Tuple[float, float, float, float]:
        q = self.orientation_wxyz
        return (float(q[1]), float(q[2]), float(q[3]), float(q[0]))


@dataclass(frozen=True)
class WireImu:
    timestamp_ns: int
    frame_id: str
    orientation_xyzw: np.ndarray  # float32 (4,) x,y,z,w
    angular_velocity: np.ndarray  # float32 (3,) rad/s
    linear_acceleration: np.ndarray  # float32 (3,) m/s^2
    flags: int = 0


# ------------------------------------------------------------------ helpers


def _root_table(buf: bytes | bytearray | memoryview, expected_file_id: Optional[bytes] = None) -> Table:
    raw = bytes(buf)
    if len(raw) < 8:
        raise WireDecodeError(f"FlatBuffer too short ({len(raw)} bytes)")
    if expected_file_id is not None:
        got = raw[4:8]
        if got != expected_file_id:
            raise WireDecodeError(f"Expected FlatBuffers file_identifier {expected_file_id!r}, got {got!r}")
    root_pos = flatbuffers.encode.Get(flatbuffers.packer.uoffset, raw, 0)
    if root_pos < 4 or root_pos > len(raw) - 4:
        raise WireDecodeError(f"Root offset {root_pos} out of bounds for buffer of length {len(raw)}")
    vtable_rel = flatbuffers.encode.Get(flatbuffers.packer.soffset, raw, root_pos)
    vtable_pos = root_pos - vtable_rel
    if vtable_pos < 0 or vtable_pos + 4 > len(raw):
        raise WireDecodeError(f"Vtable position {vtable_pos} out of bounds")
    vtable_len = flatbuffers.encode.Get(flatbuffers.packer.voffset, raw, vtable_pos)
    if vtable_len < 4 or vtable_pos + vtable_len > len(raw):
        raise WireDecodeError(f"Vtable length {vtable_len} out of bounds")
    return Table(raw, root_pos)


def _subtable(tbl: Table, vslot: int) -> Optional[Table]:
    o = tbl.Offset(vslot)
    if o == 0:
        return None
    pos = tbl.Indirect(o + tbl.Pos)
    if pos < 0 or pos + 4 > len(tbl.Bytes):
        raise WireDecodeError(f"Subtable offset {pos} out of bounds")
    return Table(tbl.Bytes, pos)


def _read_string(tbl: Table, vslot: int) -> str:
    o = tbl.Offset(vslot)
    if o == 0:
        return ""
    raw = tbl.String(o + tbl.Pos)
    return raw.decode("utf-8", errors="replace") if raw else ""


def _read_header(tbl: Table, vslot: int = 4) -> Tuple[int, str]:
    hdr = _subtable(tbl, vslot)
    if hdr is None:
        raise WireDecodeError("Message is missing required header")
    frame_id = _read_string(hdr, 6)  # id 1: frame_id
    ts_ns = 0
    o = hdr.Offset(8)  # id 2: capture_timestamp_ns
    if o != 0:
        ts_ns = int(hdr.Get(N.Int64Flags, o + hdr.Pos))
    if ts_ns == 0:
        stamp = _subtable(hdr, 4)  # id 0: deprecated stamp: Time
        if stamp is not None:
            so = stamp.Offset(4)
            if so != 0:
                ts_ns = int(stamp.Get(N.Int64Flags, so + stamp.Pos))
    return ts_ns, frame_id


def _read_tensor_meta(tbl: Table, vslot: int) -> Optional[WireTensorMeta]:
    t = _subtable(tbl, vslot)
    if t is None:
        return None
    shape = []
    so = t.Offset(6)  # id 1: shape: [int64]
    if so != 0:
        slen = t.VectorLen(so)
        sstart = t.Vector(so)
        for i in range(slen):
            shape.append(int(t.Get(N.Int64Flags, sstart + i * 8)))
    dtype_code, dtype_bits, dtype_lanes = 0, 0, 0
    do = t.Offset(8)  # id 2: DLDataType (u8, u8, u16)
    if do != 0:
        pos = do + t.Pos
        dtype_code = int(t.Get(N.Uint8Flags, pos))
        dtype_bits = int(t.Get(N.Uint8Flags, pos + 1))
        dtype_lanes = int(t.Get(N.Uint16Flags, pos + 2))
    device_type, device_id = 0, 0
    dvo = t.Offset(10)  # id 3: DLDevice (i32, i32)
    if dvo != 0:
        pos = dvo + t.Pos
        device_type = int(t.Get(N.Int32Flags, pos))
        device_id = int(t.Get(N.Int32Flags, pos + 4))
    no = t.Offset(12)  # id 4: ndim: uint32
    ndim = int(t.Get(N.Uint32Flags, no + t.Pos)) if no != 0 else len(shape)
    ao = t.Offset(4)  # id 0: data: [ubyte]
    inline_bytes = int(t.VectorLen(ao)) if ao != 0 else 0
    return WireTensorMeta(
        shape=tuple(shape),
        dtype_code=dtype_code,
        dtype_bits=dtype_bits,
        dtype_lanes=dtype_lanes,
        device_type=device_type,
        device_id=device_id,
        ndim=ndim,
        inline_bytes=inline_bytes,
    )


def _read_f32_tensor(tbl: Table, vslot: int, required: bool) -> np.ndarray:
    t = _subtable(tbl, vslot)
    if t is None:
        if required:
            raise WireDecodeError(f"Missing required float32 tensor at vtable slot {vslot}")
        return np.empty(0, dtype=np.float32)
    meta = _read_tensor_meta(tbl, vslot)
    assert meta is not None
    if (
        meta.ndim != 1
        or len(meta.shape) != 1
        or meta.shape[0] < 0
        or meta.dtype_code != DL_FLOAT
        or meta.dtype_bits != 32
        or meta.dtype_lanes != 1
        or meta.device_type != DL_CPU
    ):
        raise WireDecodeError(f"Tensor must be 1D CPU float32; got {meta}")
    ao = t.Offset(4)
    if ao == 0:
        if meta.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        raise WireDecodeError("Tensor has non-zero shape but missing data vector")
    vec_len = t.VectorLen(ao)
    vec_start = t.Vector(ao)
    expected_bytes = meta.shape[0] * 4
    if vec_len != expected_bytes or vec_start + vec_len > len(t.Bytes):
        raise WireDecodeError(f"Tensor byte length {vec_len} != shape*4 ({expected_bytes})")
    raw = bytes(t.Bytes[vec_start : vec_start + vec_len])
    return np.frombuffer(raw, dtype="<f4").copy()


def _build_f32_tensor(builder: flatbuffers.Builder, values: Sequence[float] | np.ndarray) -> int:
    arr32 = np.ascontiguousarray(values, dtype="<f4")
    data_off = builder.CreateByteVector(arr32.tobytes())
    builder.StartVector(8, 1, 8)
    builder.PrependInt64(int(arr32.size))
    shape_off = builder.EndVector()

    builder.StartObject(6)
    builder.PrependUOffsetTRelativeSlot(0, data_off, 0)
    builder.PrependUOffsetTRelativeSlot(1, shape_off, 0)
    # id 2: DLDataType (code=kDLFloat(2), bits=32, lanes=1)
    builder.Prep(2, 4)
    builder.PrependUint16(1)
    builder.PrependUint8(32)
    builder.PrependUint8(DL_FLOAT)
    builder.Slot(2)
    # id 3: DLDevice (device_type=kDLCPU(1), device_id=0)
    builder.Prep(4, 8)
    builder.PrependInt32(0)
    builder.PrependInt32(DL_CPU)
    builder.Slot(3)
    # id 4: ndim = 1
    builder.PrependUint32Slot(4, 1, 0)
    return builder.EndObject()


def _build_header(builder: flatbuffers.Builder, timestamp_ns: int, frame_id: str) -> int:
    frame_off = builder.CreateString(frame_id) if frame_id else 0
    builder.StartObject(3)
    if frame_off:
        builder.PrependUOffsetTRelativeSlot(1, frame_off, 0)
    builder.PrependInt64Slot(2, int(timestamp_ns), 0)
    return builder.EndObject()


# ------------------------------------------------------------------ codecs


def decode_joint_state(buf: bytes | bytearray | memoryview) -> WireJointState:
    tbl = _root_table(buf)
    ts_ns, frame_id = _read_header(tbl, 4)
    names = []
    no = tbl.Offset(6)  # id 1: name: [string]
    if no != 0:
        nlen = tbl.VectorLen(no)
        nstart = tbl.Vector(no)
        for i in range(nlen):
            s = tbl.String(nstart + i * 4)
            names.append(s.decode("utf-8", errors="replace") if s else "")
    pos = _read_f32_tensor(tbl, 8, required=True)
    vel = _read_f32_tensor(tbl, 10, required=True)
    eff = _read_f32_tensor(tbl, 14, required=False)
    if pos.size != vel.size or (eff.size != 0 and eff.size != pos.size):
        raise WireDecodeError(
            f"JointState array length mismatch: pos={pos.size}, vel={vel.size}, eff={eff.size}"
        )
    if names and len(names) != pos.size:
        raise WireDecodeError(f"JointState name count {len(names)} != position count {pos.size}")
    return WireJointState(
        timestamp_ns=ts_ns,
        frame_id=frame_id,
        names=tuple(names),
        position=pos,
        velocity=vel,
        effort=eff,
    )


def encode_joint_state(
    position: Sequence[float] | np.ndarray,
    velocity: Sequence[float] | np.ndarray,
    timestamp_ns: int,
    *,
    effort: Optional[Sequence[float] | np.ndarray] = None,
    names: Optional[Sequence[str]] = None,
    frame_id: str = "",
) -> bytes:
    pos = np.ascontiguousarray(position, dtype="<f4")
    vel = np.ascontiguousarray(velocity, dtype="<f4")
    if pos.size != vel.size:
        raise ValueError(f"position ({pos.size}) and velocity ({vel.size}) lengths must match")
    builder = flatbuffers.Builder(512 + pos.size * 16)
    header_off = _build_header(builder, timestamp_ns, frame_id)
    name_vec_off = 0
    if names:
        str_offs = [builder.CreateString(n) for n in names]
        builder.StartVector(4, len(str_offs), 4)
        for off in reversed(str_offs):
            builder.PrependUOffsetTRelative(off)
        name_vec_off = builder.EndVector()
    pos_off = _build_f32_tensor(builder, pos)
    vel_off = _build_f32_tensor(builder, vel)
    eff_off = _build_f32_tensor(builder, effort) if effort is not None else 0

    builder.StartObject(7)
    builder.PrependUOffsetTRelativeSlot(0, header_off, 0)
    if name_vec_off:
        builder.PrependUOffsetTRelativeSlot(1, name_vec_off, 0)
    builder.PrependUOffsetTRelativeSlot(2, pos_off, 0)
    builder.PrependUOffsetTRelativeSlot(3, vel_off, 0)
    if eff_off:
        builder.PrependUOffsetTRelativeSlot(5, eff_off, 0)
    root = builder.EndObject()
    builder.Finish(root)
    return bytes(builder.Output())


def encode_joint_command(
    position: Sequence[float] | np.ndarray,
    timestamp_ns: int,
    *,
    velocity: Optional[Sequence[float] | np.ndarray] = None,
    effort: Optional[Sequence[float] | np.ndarray] = None,
    kp: Optional[Sequence[float] | np.ndarray] = None,
    kd: Optional[Sequence[float] | np.ndarray] = None,
    names: Optional[Sequence[str]] = None,
    frame_id: str = "dora_isaac_sim_ucx",
) -> bytes:
    """Encode ``isaac.JointCommand`` with required FlatBuffers file_identifier ``"IJCM"``."""
    pos = np.ascontiguousarray(position, dtype="<f4")
    if pos.size == 0:
        raise ValueError("JointCommand position must be non-empty (Isaac Sim rejects empty commands)")
    vel = np.zeros(pos.size, dtype="<f4") if velocity is None else np.ascontiguousarray(velocity, dtype="<f4")
    eff = np.zeros(pos.size, dtype="<f4") if effort is None else np.ascontiguousarray(effort, dtype="<f4")
    if vel.size != pos.size or eff.size != pos.size:
        raise ValueError("JointCommand position, velocity, and effort lengths must match")

    builder = flatbuffers.Builder(512 + pos.size * 24)
    header_off = _build_header(builder, timestamp_ns, frame_id)
    name_vec_off = 0
    if names:
        if len(names) != pos.size:
            raise ValueError("JointCommand names length must match position length")
        str_offs = [builder.CreateString(n) for n in names]
        builder.StartVector(4, len(str_offs), 4)
        for off in reversed(str_offs):
            builder.PrependUOffsetTRelative(off)
        name_vec_off = builder.EndVector()

    pos_off = _build_f32_tensor(builder, pos)
    vel_off = _build_f32_tensor(builder, vel)
    eff_off = _build_f32_tensor(builder, eff)
    kp_off = _build_f32_tensor(builder, kp) if kp is not None else 0
    kd_off = _build_f32_tensor(builder, kd) if kd is not None else 0

    builder.StartObject(7)
    builder.PrependUOffsetTRelativeSlot(0, header_off, 0)
    if name_vec_off:
        builder.PrependUOffsetTRelativeSlot(1, name_vec_off, 0)
    builder.PrependUOffsetTRelativeSlot(2, pos_off, 0)
    builder.PrependUOffsetTRelativeSlot(3, vel_off, 0)
    builder.PrependUOffsetTRelativeSlot(4, eff_off, 0)
    if kp_off:
        builder.PrependUOffsetTRelativeSlot(5, kp_off, 0)
    if kd_off:
        builder.PrependUOffsetTRelativeSlot(6, kd_off, 0)
    root = builder.EndObject()
    builder.Finish(root, file_identifier=JOINT_COMMAND_FILE_ID)
    return bytes(builder.Output())


def decode_joint_command(buf: bytes | bytearray | memoryview) -> WireJointCommand:
    tbl = _root_table(buf, expected_file_id=JOINT_COMMAND_FILE_ID)
    ts_ns, frame_id = _read_header(tbl, 4)
    names = []
    no = tbl.Offset(6)
    if no != 0:
        nlen = tbl.VectorLen(no)
        nstart = tbl.Vector(no)
        for i in range(nlen):
            s = tbl.String(nstart + i * 4)
            names.append(s.decode("utf-8", errors="replace") if s else "")
    pos = _read_f32_tensor(tbl, 8, required=True)
    vel = _read_f32_tensor(tbl, 10, required=True)
    eff = _read_f32_tensor(tbl, 12, required=True)
    kp = _read_f32_tensor(tbl, 14, required=False)
    kd = _read_f32_tensor(tbl, 16, required=False)
    if pos.size == 0 or vel.size != pos.size or eff.size != pos.size:
        raise WireDecodeError("JointCommand position/velocity/effort must be non-empty and equal length")
    if names and len(names) != pos.size:
        raise WireDecodeError("JointCommand name count mismatch")
    return WireJointCommand(
        timestamp_ns=ts_ns,
        frame_id=frame_id,
        names=tuple(names),
        position=pos,
        velocity=vel,
        effort=eff,
        kp=kp if kp.size else None,
        kd=kd if kd.size else None,
    )


def decode_time(buf: bytes | bytearray | memoryview) -> WireTime:
    tbl = _root_table(buf)
    o0 = tbl.Offset(4)
    o1 = tbl.Offset(6)
    t_ns = int(tbl.Get(N.Int64Flags, o0 + tbl.Pos)) if o0 != 0 else 0
    acq_ns = int(tbl.Get(N.Int64Flags, o1 + tbl.Pos)) if o1 != 0 else 0
    return WireTime(time_ns=t_ns, acqtime_ns=acq_ns)


def encode_time(time_ns: int, acqtime_ns: int = 0) -> bytes:
    builder = flatbuffers.Builder(64)
    builder.StartObject(2)
    builder.PrependInt64Slot(0, int(time_ns), 0)
    builder.PrependInt64Slot(1, int(acqtime_ns), 0)
    root = builder.EndObject()
    builder.Finish(root)
    return bytes(builder.Output())


def decode_image_meta(buf: bytes | bytearray | memoryview) -> WireImageMeta:
    tbl = _root_table(buf)
    ts_ns, frame_id = _read_header(tbl, 4)
    ho = tbl.Offset(6)
    wo = tbl.Offset(8)
    eo = tbl.Offset(10)
    height = int(tbl.Get(N.Int32Flags, ho + tbl.Pos)) if ho != 0 else 0
    width = int(tbl.Get(N.Int32Flags, wo + tbl.Pos)) if wo != 0 else 0
    enc_id = int(tbl.Get(N.Uint8Flags, eo + tbl.Pos)) if eo != 0 else 0
    tensor = _read_tensor_meta(tbl, 12)
    if width <= 0 or height <= 0:
        raise WireDecodeError(f"Invalid Image dimensions: {width}x{height}")
    return WireImageMeta(
        timestamp_ns=ts_ns,
        frame_id=frame_id,
        width=width,
        height=height,
        encoding_id=enc_id,
        encoding=IMAGE_ENCODING_NAMES.get(enc_id, f"unknown({enc_id})"),
        tensor=tensor,
    )


def _subtable(tbl: Table, vtable_offset: int) -> Optional[Table]:
    o = tbl.Offset(vtable_offset)
    if o == 0:
        return None
    pos = tbl.Indirect(o + tbl.Pos)
    return Table(tbl.Bytes, pos)


def decode_odometry(buf: bytes | bytearray | memoryview) -> WireOdometry:
    """Decode Isaac Sim 6.2 ``isaac.Odometry`` FlatBuffer."""
    tbl = _root_table(buf)
    ts_ns, frame_id = _read_header(tbl, 4)

    pos = np.zeros(3, dtype="<f4")
    ori = np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4")
    pose_cov = _subtable(tbl, 6)
    if pose_cov is not None:
        pose = _subtable(pose_cov, 4)
        if pose is not None:
            p = _read_f32_tensor(pose, 4, required=False)
            if p.size >= 3:
                pos = p[:3].copy()
            q = _read_f32_tensor(pose, 6, required=False)
            if q.size >= 4:
                ori = q[:4].copy()

    lin = np.zeros(3, dtype="<f4")
    ang = np.zeros(3, dtype="<f4")
    twist_cov = _subtable(tbl, 8)
    if twist_cov is not None:
        twist = _subtable(twist_cov, 4)
        if twist is not None:
            lv = _read_f32_tensor(twist, 4, required=False)
            if lv.size >= 3:
                lin = lv[:3].copy()
            av = _read_f32_tensor(twist, 6, required=False)
            if av.size >= 3:
                ang = av[:3].copy()

    return WireOdometry(
        timestamp_ns=ts_ns,
        frame_id=frame_id,
        position=pos,
        orientation_wxyz=ori,
        linear_velocity=lin,
        angular_velocity=ang,
    )


def encode_odometry(
    position: Sequence[float] | np.ndarray,
    orientation_wxyz: Sequence[float] | np.ndarray,
    linear_velocity: Sequence[float] | np.ndarray,
    angular_velocity: Sequence[float] | np.ndarray,
    timestamp_ns: int,
    *,
    frame_id: str = "",
) -> bytes:
    """Encode Isaac Sim 6.2 ``isaac.Odometry`` FlatBuffer."""
    builder = flatbuffers.Builder(512)
    header_off = _build_header(builder, timestamp_ns, frame_id)

    pos_t = _build_f32_tensor(builder, np.ascontiguousarray(position, dtype="<f4")[:3])
    ori_t = _build_f32_tensor(builder, np.ascontiguousarray(orientation_wxyz, dtype="<f4")[:4])
    builder.StartObject(2)
    builder.PrependUOffsetTRelativeSlot(0, pos_t, 0)
    builder.PrependUOffsetTRelativeSlot(1, ori_t, 0)
    pose_off = builder.EndObject()

    builder.StartObject(2)
    builder.PrependUOffsetTRelativeSlot(0, pose_off, 0)
    pose_cov_off = builder.EndObject()

    lin_t = _build_f32_tensor(builder, np.ascontiguousarray(linear_velocity, dtype="<f4")[:3])
    ang_t = _build_f32_tensor(builder, np.ascontiguousarray(angular_velocity, dtype="<f4")[:3])
    builder.StartObject(2)
    builder.PrependUOffsetTRelativeSlot(0, lin_t, 0)
    builder.PrependUOffsetTRelativeSlot(1, ang_t, 0)
    twist_off = builder.EndObject()

    builder.StartObject(2)
    builder.PrependUOffsetTRelativeSlot(0, twist_off, 0)
    twist_cov_off = builder.EndObject()

    builder.StartObject(3)
    builder.PrependUOffsetTRelativeSlot(0, header_off, 0)
    builder.PrependUOffsetTRelativeSlot(1, pose_cov_off, 0)
    builder.PrependUOffsetTRelativeSlot(2, twist_cov_off, 0)
    root = builder.EndObject()
    builder.Finish(root)
    return bytes(builder.Output())


def decode_imu(buf: bytes | bytearray | memoryview) -> WireImu:
    """Decode Isaac Sim 6.2 ``holoscan.schema.Imu`` FlatBuffer."""
    tbl = _root_table(buf)
    ts_ns, frame_id = _read_header(tbl, 4)

    ori = np.array([0.0, 0.0, 0.0, 1.0], dtype="<f4")
    o_ori = tbl.Offset(6)
    if o_ori != 0:
        p = o_ori + tbl.Pos
        ori = np.array(
            [
                tbl.Get(N.Float32Flags, p + 0),
                tbl.Get(N.Float32Flags, p + 4),
                tbl.Get(N.Float32Flags, p + 8),
                tbl.Get(N.Float32Flags, p + 12),
            ],
            dtype="<f4",
        )

    ang = np.zeros(3, dtype="<f4")
    o_ang = tbl.Offset(8)
    if o_ang != 0:
        p = o_ang + tbl.Pos
        ang = np.array(
            [
                tbl.Get(N.Float32Flags, p + 0),
                tbl.Get(N.Float32Flags, p + 4),
                tbl.Get(N.Float32Flags, p + 8),
            ],
            dtype="<f4",
        )

    acc = np.zeros(3, dtype="<f4")
    o_acc = tbl.Offset(10)
    if o_acc != 0:
        p = o_acc + tbl.Pos
        acc = np.array(
            [
                tbl.Get(N.Float32Flags, p + 0),
                tbl.Get(N.Float32Flags, p + 4),
                tbl.Get(N.Float32Flags, p + 8),
            ],
            dtype="<f4",
        )

    o_flags = tbl.Offset(12)
    flags = int(tbl.Get(N.Uint8Flags, o_flags + tbl.Pos)) if o_flags != 0 else 0

    return WireImu(
        timestamp_ns=ts_ns,
        frame_id=frame_id,
        orientation_xyzw=ori,
        angular_velocity=ang,
        linear_acceleration=acc,
        flags=flags,
    )


def encode_imu(
    orientation_xyzw: Sequence[float] | np.ndarray,
    angular_velocity: Sequence[float] | np.ndarray,
    linear_acceleration: Sequence[float] | np.ndarray,
    timestamp_ns: int,
    *,
    frame_id: str = "base_link",
    flags: int = 1,
) -> bytes:
    """Encode Isaac Sim 6.2 ``holoscan.schema.Imu`` FlatBuffer."""
    builder = flatbuffers.Builder(256)
    header_off = _build_header(builder, timestamp_ns, frame_id)

    builder.StartObject(8)
    builder.PrependUOffsetTRelativeSlot(0, header_off, 0)

    builder.Prep(4, 16)
    builder.PrependFloat32(float(orientation_xyzw[3]))
    builder.PrependFloat32(float(orientation_xyzw[2]))
    builder.PrependFloat32(float(orientation_xyzw[1]))
    builder.PrependFloat32(float(orientation_xyzw[0]))
    builder.Slot(1)

    builder.Prep(4, 12)
    builder.PrependFloat32(float(angular_velocity[2]))
    builder.PrependFloat32(float(angular_velocity[1]))
    builder.PrependFloat32(float(angular_velocity[0]))
    builder.Slot(2)

    builder.Prep(4, 12)
    builder.PrependFloat32(float(linear_acceleration[2]))
    builder.PrependFloat32(float(linear_acceleration[1]))
    builder.PrependFloat32(float(linear_acceleration[0]))
    builder.Slot(3)

    builder.PrependUint8Slot(4, int(flags) & 0xFF, 0)
    root = builder.EndObject()
    builder.Finish(root)
    return bytes(builder.Output())
