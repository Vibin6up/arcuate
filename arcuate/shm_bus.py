"""Shared-memory GPU-2 avatar conditioning bus and ZeroMQ span IPC channel."""

from __future__ import annotations

import ctypes
from enum import IntEnum
import json
from multiprocessing.shared_memory import SharedMemory
import os
import struct
import time
from typing import Any

import numpy as np
from scipy.signal import firwin, upfirdn
import zmq

SHM_BUS_MAGIC = 0x4152435541544531  # "ARCUATE1"
SHM_BUS_VERSION = 1

PCM_24K_SAMPLES = 1920  # 80 ms @ 24 kHz
PCM_16K_SAMPLES = 1280  # 80 ms @ 16 kHz
KINEMATIC_VEC_DIM = 12
MIMI_CODEBOOKS = 8
PLATONIC_KEY_DIM = 256
PLATONIC_KEY_BYTES = PLATONIC_KEY_DIM * 2  # 512 bytes (256 x bfloat16/uint16)

KINEMATIC_AFFECT_FIELDS: tuple[str, ...] = (
    "gaze_yaw_deg",
    "gaze_pitch_deg",
    "head_nod_amp",
    "head_nod_hz",
    "emo_neutral",
    "emo_warm_happy",
    "emo_empathetic",
    "emo_curious",
    "emo_surprised",
    "emo_serious",
    "blink_impulse",
    "arousal_rms",
)


class DialogueState(IntEnum):
    """Turn-taking and synthesis state exposed on the avatar conditioning bus."""

    IDLE_LISTENING = 0
    USER_SPEAKING = 1
    THINKING_RETRIEVING = 2
    SPEAKING_FILLER_BACKCHANNEL = 3
    SPEAKING_GROUNDED_ANSWER = 4
    BARGE_IN_INTERRUPTED = 5


class AvatarConditioningFrame(ctypes.Structure):
    """Packed 80 ms (12.5 Hz) conditioning frame for audio + future GPU-2 avatar."""

    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("mimi_frame_idx", ctypes.c_uint64),
        ("audio_pts_ns", ctypes.c_int64),
        ("playout_pts_ns", ctypes.c_int64),
        ("dialogue_state", ctypes.c_uint8),
        ("pcm_24k_s16", ctypes.c_int16 * PCM_24K_SAMPLES),
        ("pcm_16k_f32", ctypes.c_float * PCM_16K_SAMPLES),
        ("kinematic_affect_vec", ctypes.c_float * KINEMATIC_VEC_DIM),
        ("mimi_codes_int16", ctypes.c_int16 * MIMI_CODEBOOKS),
    ]

    _platonic_key: np.ndarray | None = None
    _has_platonic_key: bool = False

    @property
    def platonic_key(self) -> np.ndarray | None:
        """Optional float32[256] Platonic representation key attached to this frame."""
        return self._platonic_key

    @platonic_key.setter
    def platonic_key(self, value: np.ndarray | None) -> None:
        self._platonic_key = value

    @property
    def has_platonic_key(self) -> bool:
        """Whether a valid 512-byte Platonic key was published for this frame."""
        return self._has_platonic_key

    @has_platonic_key.setter
    def has_platonic_key(self, value: bool) -> None:
        self._has_platonic_key = bool(value)

    def __getitem__(self, key: str) -> Any:
        if key == "platonic_key":
            return self._platonic_key
        if key == "has_platonic_key":
            return self._has_platonic_key
        if key in {f[0] for f in self._fields_}:
            return getattr(self, key)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return key in {"platonic_key", "has_platonic_key"} or key in {f[0] for f in self._fields_}

    def get(self, key: str, default: Any = None) -> Any:
        """Dict-style accessor supporting both struct fields and Platonic key metadata."""
        try:
            return self[key]
        except KeyError:
            return default


# Header layout stored at offset 0 of the shared memory segment (64 bytes).
# <QIIQqQB23s -> magic(8), version(4), capacity(4), write_seq(8),
# presentation_delay_ns(8), barge_in_epoch(8), active_dialogue_state(1), reserved(23)
_HEADER_STRUCT = struct.Struct("<QIIQqQB23s")
_HEADER_SIZE = _HEADER_STRUCT.size
_FRAME_SIZE = ctypes.sizeof(AvatarConditioningFrame)

# Sidecar Platonic key slot layout appended after the ring frames (64-byte aligned).
_PLATONIC_SLOT_DTYPE = np.dtype(
    [
        ("frame_idx", "<i8"),
        ("barge_in_epoch", "<u8"),
        ("key_bf16", "<u2", (PLATONIC_KEY_DIM,)),
    ],
    align=False,
)


def _f32_to_bf16_u16(vec: np.ndarray | list[float]) -> np.ndarray:
    """Convert float32[256] vector to IEEE-754 bfloat16 uint16 bit patterns (RNE)."""
    arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float32).reshape(-1))
    if arr.size != PLATONIC_KEY_DIM:
        raise ValueError(
            f"platonic_key must have {PLATONIC_KEY_DIM} floats, got {arr.size}"
        )
    u32 = arr.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + rounding_bias) >> np.uint32(16)
    nan_bf16 = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(is_nan, nan_bf16, rounded).astype("<u2", copy=False)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert bfloat16 uint16[256] bit patterns back to float32[256]."""
    arr = np.asarray(u16, dtype=np.uint16).reshape(-1)
    if arr.size != PLATONIC_KEY_DIM:
        raise ValueError(
            f"platonic_key uint16 array must have {PLATONIC_KEY_DIM} elements, got {arr.size}"
        )
    u32 = arr.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def pack_platonic_key_bf16(vec_256: np.ndarray | list[float]) -> bytes:
    """Pack a 256-D float vector into an exact 512-byte little-endian bfloat16 payload."""
    return _f32_to_bf16_u16(vec_256).tobytes()


def unpack_platonic_key_bf16(raw_512_bytes: bytes | bytearray | memoryview) -> np.ndarray:
    """Unpack a 512-byte little-endian bfloat16 payload into a ``float32[256]`` vector."""
    if len(raw_512_bytes) != PLATONIC_KEY_BYTES:
        raise ValueError(
            f"Expected {PLATONIC_KEY_BYTES} bytes for Platonic key, got {len(raw_512_bytes)}"
        )
    u16 = np.frombuffer(raw_512_bytes, dtype="<u2")
    return _bf16_u16_to_f32(u16)


class Polyphase24kTo16kResampler:
    """Stateful causal polyphase 24 kHz -> 16 kHz resampler (2/3 rational rate).

    Maintains a 33-sample input overlap buffer across 1920-sample (80 ms) ticks so
    each tick emits 1280 samples @ 16 kHz with zero chunk-boundary discontinuities.
    """

    _UP = 2
    _DOWN = 3
    _HALF_LEN = 30  # 10 * max(up, down)
    _HIST_LEN = 33  # 33 * 2 = 66 >= filter_len - 1 (60), and (33 * 2) // 3 = 22
    _OUT_OFFSET = (_HIST_LEN * _UP) // _DOWN

    def __init__(self) -> None:
        self._kernel: np.ndarray = (
            firwin(2 * self._HALF_LEN + 1, 1.0 / self._DOWN, window=("kaiser", 5.0))
            * self._UP
        ).astype(np.float64)
        self._hist: np.ndarray = np.zeros(self._HIST_LEN, dtype=np.float64)

    def reset(self) -> None:
        """Clear filter overlap history (e.g. on barge-in flush)."""
        self._hist.fill(0.0)

    def process_frame(self, pcm_24k_f32: np.ndarray) -> np.ndarray:
        """Resample exactly 1920 samples @ 24 kHz to 1280 float32 samples @ 16 kHz."""
        if pcm_24k_f32.shape != (PCM_24K_SAMPLES,):
            raise ValueError(
                f"Expected shape ({PCM_24K_SAMPLES},), got {pcm_24k_f32.shape}"
            )
        buf = np.concatenate((self._hist, pcm_24k_f32.astype(np.float64, copy=False)))
        resampled = upfirdn(self._kernel, buf, up=self._UP, down=self._DOWN)
        out = resampled[self._OUT_OFFSET : self._OUT_OFFSET + PCM_16K_SAMPLES].astype(
            np.float32
        )
        self._hist[:] = pcm_24k_f32[-self._HIST_LEN :]
        return out


def _normalize_pcm_24k(pcm_24k: np.ndarray | list[float] | list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Convert input 24 kHz audio chunk into (int16[1920], float32[1920])."""
    arr = np.asarray(pcm_24k)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size < PCM_24K_SAMPLES:
        padded = np.zeros(PCM_24K_SAMPLES, dtype=arr.dtype)
        padded[: arr.size] = arr
        arr = padded
    elif arr.size > PCM_24K_SAMPLES:
        arr = arr[:PCM_24K_SAMPLES]

    if np.issubdtype(arr.dtype, np.integer):
        s16 = np.clip(arr, -32768, 32767).astype(np.int16, copy=False)
        f32 = (s16.astype(np.float32) / 32768.0).astype(np.float32, copy=False)
    else:
        f32 = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)
        s16 = np.clip(np.rint(f32 * 32767.0), -32768, 32767).astype(np.int16)
    return s16, f32


class ShmAvatarBus:
    """Lock-free ``/dev/shm`` ring buffer for 12.5 Hz ``AvatarConditioningFrame`` ticks."""

    def __init__(
        self,
        name: str = "arcuate_avatar_bus",
        capacity_frames: int = 128,
        presentation_delay_ms: float = 0.0,
        create: bool = True,
    ) -> None:
        if capacity_frames <= 0:
            raise ValueError(f"capacity_frames must be positive, got {capacity_frames}")
        self.name = name
        self.capacity_frames = capacity_frames
        self.presentation_delay_ns = int(round(presentation_delay_ms * 1_000_000.0))
        self._resampler = Polyphase24kTo16kResampler()
        self._closed = False
        self._platonic_slots: np.ndarray | None = None

        frames_end = _HEADER_SIZE + capacity_frames * _FRAME_SIZE
        sidecar_offset = (frames_end + 63) & ~63
        total_size = sidecar_offset + capacity_frames * _PLATONIC_SLOT_DTYPE.itemsize
        if create:
            try:
                self._shm = SharedMemory(name=name, create=True, size=total_size)
            except FileExistsError:
                stale = SharedMemory(name=name, create=False)
                stale.close()
                stale.unlink()
                self._shm = SharedMemory(name=name, create=True, size=total_size)
            self._write_header(
                write_seq=0,
                barge_in_epoch=0,
                active_state=int(DialogueState.IDLE_LISTENING),
            )
            ctypes.memset(
                ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf, _HEADER_SIZE)),
                0,
                capacity_frames * _FRAME_SIZE,
            )
            self._sidecar_offset = sidecar_offset
            self._init_platonic_view(zero_slots=True)
        else:
            self._shm = SharedMemory(name=name, create=False)
            magic, version, cap, _, pres_ns, _, _ = self._read_header()
            if magic != SHM_BUS_MAGIC or version != SHM_BUS_VERSION:
                self._shm.close()
                raise RuntimeError(
                    f"Invalid ShmAvatarBus header (magic={magic:#x}, version={version})"
                )
            self.capacity_frames = cap
            if presentation_delay_ms == 0.0:
                self.presentation_delay_ns = pres_ns
            actual_frames_end = _HEADER_SIZE + cap * _FRAME_SIZE
            self._sidecar_offset = (actual_frames_end + 63) & ~63
            expected_total = self._sidecar_offset + cap * _PLATONIC_SLOT_DTYPE.itemsize
            if self._shm.size >= expected_total:
                self._init_platonic_view(zero_slots=False)

    def _init_platonic_view(self, zero_slots: bool) -> None:
        self._platonic_slots = np.frombuffer(
            self._shm.buf,
            dtype=_PLATONIC_SLOT_DTYPE,
            count=self.capacity_frames,
            offset=self._sidecar_offset,
        )
        if zero_slots:
            self._clear_platonic_slots()

    def _clear_platonic_slots(self) -> None:
        if self._platonic_slots is None:
            return
        self._platonic_slots["frame_idx"].fill(-1)
        self._platonic_slots["barge_in_epoch"].fill(0)
        self._platonic_slots["key_bf16"].fill(0)

    def _write_platonic_slot(self, frame_idx: int, epoch: int, bf16_u16: np.ndarray) -> None:
        if self._platonic_slots is None:
            raise RuntimeError("SharedMemory segment does not have a Platonic key sidecar.")
        slot = frame_idx % self.capacity_frames
        rec = self._platonic_slots[slot]
        rec["frame_idx"] = -1
        rec["key_bf16"][:] = bf16_u16
        rec["barge_in_epoch"] = epoch
        rec["frame_idx"] = frame_idx

    def _read_header(self) -> tuple[int, int, int, int, int, int, int]:
        magic, version, cap, write_seq, pres_ns, epoch, state, _ = _HEADER_STRUCT.unpack_from(
            self._shm.buf, 0
        )
        return magic, version, cap, write_seq, pres_ns, epoch, state

    def _write_header(
        self,
        write_seq: int,
        barge_in_epoch: int,
        active_state: int,
    ) -> None:
        _HEADER_STRUCT.pack_into(
            self._shm.buf,
            0,
            SHM_BUS_MAGIC,
            SHM_BUS_VERSION,
            self.capacity_frames,
            write_seq,
            self.presentation_delay_ns,
            barge_in_epoch,
            active_state,
            b"\x00" * 23,
        )

    def _slot_offset(self, frame_idx: int) -> int:
        slot = frame_idx % self.capacity_frames
        return _HEADER_SIZE + slot * _FRAME_SIZE

    @property
    def active_state(self) -> DialogueState:
        """Return the current bus-wide dialogue state."""
        _, _, _, _, _, _, state = self._read_header()
        return DialogueState(state)

    @property
    def barge_in_epoch(self) -> int:
        """Return the monotonically increasing barge-in flush counter."""
        _, _, _, _, _, epoch, _ = self._read_header()
        return epoch

    def latest_index(self) -> int:
        """Return the latest written ``mimi_frame_idx``, or ``-1`` if empty."""
        _, _, _, write_seq, _, _, _ = self._read_header()
        return int(write_seq) - 1

    def push_frame(
        self,
        pcm_24k: np.ndarray | list[float] | list[int],
        dialogue_state: DialogueState | int,
        kinematic_vec: np.ndarray | list[float] | None = None,
        mimi_codes: np.ndarray | list[int] | None = None,
        platonic_key: np.ndarray | list[float] | None = None,
    ) -> AvatarConditioningFrame:
        """Resample 24 kHz -> 16 kHz statefully and publish a conditioning frame."""
        if self._closed:
            raise RuntimeError("Cannot push_frame on a closed ShmAvatarBus.")

        _, _, _, write_seq, _, epoch, _ = self._read_header()
        bf16_u16 = _f32_to_bf16_u16(platonic_key) if platonic_key is not None else None
        s16_24k, f32_24k = _normalize_pcm_24k(pcm_24k)
        f32_16k = self._resampler.process_frame(f32_24k)

        now_ns = time.monotonic_ns()
        playout_ns = now_ns + self.presentation_delay_ns
        state_val = int(DialogueState(dialogue_state))

        frame = AvatarConditioningFrame()
        frame.mimi_frame_idx = write_seq
        frame.audio_pts_ns = now_ns
        frame.playout_pts_ns = playout_ns
        frame.dialogue_state = state_val

        ctypes.memmove(frame.pcm_24k_s16, s16_24k.ctypes.data, s16_24k.nbytes)
        ctypes.memmove(frame.pcm_16k_f32, f32_16k.ctypes.data, f32_16k.nbytes)

        if kinematic_vec is not None:
            k_arr = np.asarray(kinematic_vec, dtype=np.float32).reshape(-1)
            if k_arr.size != KINEMATIC_VEC_DIM:
                raise ValueError(
                    f"kinematic_vec must have {KINEMATIC_VEC_DIM} floats, got {k_arr.size}"
                )
            ctypes.memmove(frame.kinematic_affect_vec, k_arr.ctypes.data, k_arr.nbytes)

        if mimi_codes is not None:
            m_arr = np.asarray(mimi_codes, dtype=np.int16).reshape(-1)
            if m_arr.size != MIMI_CODEBOOKS:
                raise ValueError(
                    f"mimi_codes must have {MIMI_CODEBOOKS} int16 values, got {m_arr.size}"
                )
            ctypes.memmove(frame.mimi_codes_int16, m_arr.ctypes.data, m_arr.nbytes)

        offset = self._slot_offset(write_seq)
        self._shm.buf[offset : offset + _FRAME_SIZE] = memoryview(frame).cast("B")

        if bf16_u16 is not None:
            self._write_platonic_slot(write_seq, epoch, bf16_u16)
            frame.has_platonic_key = True
            frame.platonic_key = _bf16_u16_to_f32(bf16_u16)
        elif self._platonic_slots is not None:
            slot = write_seq % self.capacity_frames
            rec = self._platonic_slots[slot]
            if int(rec["frame_idx"]) != write_seq or int(rec["barge_in_epoch"]) != epoch:
                rec["frame_idx"] = -1

        self._write_header(
            write_seq=write_seq + 1,
            barge_in_epoch=epoch,
            active_state=state_val,
        )
        return frame

    def push_platonic_key(self, frame_idx: int, vec_256: np.ndarray | list[float]) -> None:
        """Write a 512-byte bfloat16 Platonic representation key keyed to ``frame_idx``."""
        if self._closed:
            raise RuntimeError("Cannot push_platonic_key on a closed ShmAvatarBus.")
        if frame_idx < 0:
            raise ValueError(f"frame_idx must be non-negative, got {frame_idx}")
        bf16_u16 = _f32_to_bf16_u16(vec_256)
        _, _, _, _, _, epoch, _ = self._read_header()
        self._write_platonic_slot(frame_idx, epoch, bf16_u16)

    def read_platonic_key(self, frame_idx: int) -> np.ndarray | None:
        """Read the ``float32[256]`` Platonic key for ``frame_idx``, or ``None`` if absent."""
        if self._closed:
            raise RuntimeError("Cannot read_platonic_key on a closed ShmAvatarBus.")
        if frame_idx < 0 or self._platonic_slots is None:
            return None
        _, _, cap, write_seq, _, current_epoch, _ = self._read_header()
        if write_seq > cap and frame_idx < write_seq - cap:
            return None
        slot = frame_idx % self.capacity_frames
        rec = self._platonic_slots[slot]
        for _ in range(2):
            tag = int(rec["frame_idx"])
            if tag != frame_idx:
                return None
            ep = int(rec["barge_in_epoch"])
            if ep != current_epoch:
                return None
            raw_u16 = rec["key_bf16"].copy()
            if int(rec["frame_idx"]) == frame_idx and int(rec["barge_in_epoch"]) == ep:
                return _bf16_u16_to_f32(raw_u16)
        return None

    def read_frame(self, idx: int) -> AvatarConditioningFrame:
        """Read a copy of frame ``idx`` (plus optional Platonic key) from shared memory."""
        if self._closed:
            raise RuntimeError("Cannot read_frame on a closed ShmAvatarBus.")
        _, _, cap, write_seq, _, _, _ = self._read_header()
        if idx < 0 or idx >= write_seq or idx < write_seq - cap:
            raise IndexError(
                f"Frame index {idx} out of ring window [{max(0, write_seq - cap)}, {write_seq - 1}]"
            )
        offset = self._slot_offset(idx)
        frame = AvatarConditioningFrame.from_buffer_copy(self._shm.buf, offset)
        key = self.read_platonic_key(idx)
        frame.has_platonic_key = key is not None
        frame.platonic_key = key
        return frame

    def flush_on_barge_in(self) -> float:
        """Transition bus to ``BARGE_IN_INTERRUPTED`` and clear pending playout frames."""
        if self._closed:
            raise RuntimeError("Cannot flush_on_barge_in on a closed ShmAvatarBus.")
        t0_ns = time.perf_counter_ns()
        _, _, cap, write_seq, _, epoch, _ = self._read_header()

        self._resampler.reset()
        barge_state = int(DialogueState.BARGE_IN_INTERRUPTED)
        self._write_header(
            write_seq=write_seq,
            barge_in_epoch=epoch + 1,
            active_state=barge_state,
        )
        self._clear_platonic_slots()

        # Zero pending audio/code payloads in populated ring slots while preserving indices.
        num_populated = min(write_seq, cap)
        start_idx = write_seq - num_populated
        pcm24_off = AvatarConditioningFrame.pcm_24k_s16.offset
        pcm_total_bytes = _FRAME_SIZE - pcm24_off
        state_off = AvatarConditioningFrame.dialogue_state.offset

        base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf, 0))
        for idx in range(start_idx, write_seq):
            slot_off = self._slot_offset(idx)
            self._shm.buf[slot_off + state_off] = barge_state
            ctypes.memset(base_ptr + slot_off + pcm24_off, 0, pcm_total_bytes)

        return (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    def close(self, unlink: bool = False) -> None:
        """Close the shared memory handle and optionally unlink ``/dev/shm`` backing."""
        if not self._closed:
            self._platonic_slots = None
            self._shm.close()
            self._closed = True
        if unlink:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> ShmAvatarBus:
        return self

    def __exit__(self, *_: object) -> None:
        self.close(unlink=False)


class SpanIPCChannel:
    """ZeroMQ ``PAIR`` / ``PUB-SUB`` channel over ``ipc:///dev/shm/arcuate_spans.sock``."""

    def __init__(
        self,
        endpoint: str = "ipc:///dev/shm/arcuate_spans.sock",
        mode: str = "pair",
        bind: bool = True,
        topic: str = "",
        snd_hwm: int = 256,
        rcv_hwm: int = 256,
        rcv_timeout_ms: int = 1000,
    ) -> None:
        mode_norm = mode.lower()
        if mode_norm not in {"pair", "pub", "sub"}:
            raise ValueError(f"Unsupported ZeroMQ mode {mode!r}; expected 'pair', 'pub', or 'sub'")

        self.endpoint = endpoint
        self.mode = mode_norm
        self.bind = bind
        self.topic = topic
        self._ctx = zmq.Context()

        sock_type = {
            "pair": zmq.PAIR,
            "pub": zmq.PUB,
            "sub": zmq.SUB,
        }[mode_norm]
        self._sock = self._ctx.socket(sock_type)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.SNDHWM, snd_hwm)
        self._sock.setsockopt(zmq.RCVHWM, rcv_hwm)
        self._sock.setsockopt(zmq.RCVTIMEO, rcv_timeout_ms)

        if mode_norm == "sub":
            self._sock.setsockopt(zmq.SUBSCRIBE, topic.encode("utf-8"))

        if bind:
            if endpoint.startswith("ipc://"):
                sock_path = endpoint[len("ipc://") :]
                parent = os.path.dirname(sock_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                if os.path.exists(sock_path):
                    os.unlink(sock_path)
            self._sock.bind(endpoint)
        else:
            self._sock.connect(endpoint)

    def send_json(self, payload: dict[str, Any], topic: str = "") -> None:
        """Send a JSON-serializable directive payload over ZeroMQ."""
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if self.mode == "pub" and topic:
            self._sock.send_multipart([topic.encode("utf-8"), raw])
        else:
            self._sock.send(raw)

    def send_directive(
        self,
        kind: str,
        text: str = "",
        tone: str = "warm",
        rate: str = "normal",
        extra: dict[str, Any] | None = None,
        topic: str = "",
    ) -> None:
        """Send a structured ``<ret>``, ``<preface>``, ``<oral>``, or style directive."""
        msg: dict[str, Any] = {
            "kind": kind,
            "text": text,
            "tone": tone,
            "rate": rate,
            "ts_ns": time.monotonic_ns(),
        }
        if extra:
            msg.update(extra)
        self.send_json(msg, topic=topic)

    def recv_json(self, timeout_ms: int | None = None) -> dict[str, Any] | None:
        """Receive and decode one JSON message, returning ``None`` on timeout."""
        if timeout_ms is not None:
            self._sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        try:
            frames = self._sock.recv_multipart()
        except zmq.Again:
            return None
        raw = frames[-1]
        return json.loads(raw.decode("utf-8"))

    def close(self) -> None:
        """Close the ZeroMQ socket and terminate its context."""
        if not self._sock.closed:
            self._sock.close(linger=0)
        if not self._ctx.closed:
            self._ctx.term()

    def __enter__(self) -> SpanIPCChannel:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
