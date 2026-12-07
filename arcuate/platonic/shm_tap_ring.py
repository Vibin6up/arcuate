"""Zero-copy POSIX ``/dev/shm`` ring buffer for Strata Platonic latent taps."""

from __future__ import annotations

import ctypes
from multiprocessing.shared_memory import SharedMemory
import struct
import time
from typing import Any
import zlib

import numpy as np

from arcuate.shm_bus import (
    PLATONIC_KEY_BYTES,
    PLATONIC_KEY_DIM,
    pack_platonic_key_bf16,
    unpack_platonic_key_bf16,
)

PLATONIC_TAP_MAGIC = 0x504C41545F544150  # "PLAT_TAP"
PLATONIC_TAP_VERSION = 1
PLATONIC_RANK_K = PLATONIC_KEY_DIM  # 256
PLATONIC_HEADER_SIZE = 64
PLATONIC_FRAME_SIZE = 576
PLATONIC_CRC_OFFSET = 552
PLATONIC_COORDS_OFFSET = 36

# Frame flags (shared with Strata C++ offline patch)
PLATONIC_FLAG_NONE = 0
PLATONIC_FLAG_PREFILL = 1 << 0
PLATONIC_FLAG_MTP_DRAFT = 1 << 1
PLATONIC_FLAG_SINK_TOKEN = 1 << 2
PLATONIC_FLAG_EOS = 1 << 3
PLATONIC_FLAG_RESUMED = 1 << 4

# Header flags
PLATONIC_HEADER_FLAG_BARGE_INVALIDATED = 1 << 0


class PlatonicTapHeader(ctypes.Structure):
    """Cache-line-aligned (64 B) header at offset 0 of ``/dev/shm/strata_platonic_tap``."""

    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_uint64),
        ("version", ctypes.c_uint32),
        ("capacity", ctypes.c_uint32),
        ("d_model", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint16),
        ("rank_k", ctypes.c_uint16),
        ("write_seq", ctypes.c_uint64),
        ("barge_epoch", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("_reserved", ctypes.c_uint8 * 20),
    ]


class PlatonicTapFrame(ctypes.Structure):
    """Cache-line-aligned (576 B = 9 x 64 B) latent coordinate frame from Strata."""

    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("seq_id", ctypes.c_uint64),
        ("token_idx", ctypes.c_uint64),
        ("token_id", ctypes.c_int32),
        ("layer_idx", ctypes.c_uint16),
        ("rank_k", ctypes.c_uint16),
        ("monotonic_ns", ctypes.c_uint64),
        ("residual_norm", ctypes.c_float),
        ("bf16_coords", ctypes.c_uint16 * PLATONIC_RANK_K),
        ("flags", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
        ("_pad", ctypes.c_uint8 * 20),
    ]


assert ctypes.sizeof(PlatonicTapHeader) == PLATONIC_HEADER_SIZE
assert ctypes.sizeof(PlatonicTapFrame) == PLATONIC_FRAME_SIZE
assert PlatonicTapFrame.crc32.offset == PLATONIC_CRC_OFFSET
assert PlatonicTapFrame.bf16_coords.offset == PLATONIC_COORDS_OFFSET

# Fast struct codecs matching the exact packed ctypes layouts above.
_HEADER_STRUCT = struct.Struct("<QIIIHHQQIQ12s")
_HEADER_SEQ_STRUCT = struct.Struct("<QQI")  # write_seq(24), barge_epoch(32), flags(40)
_HEADER_BARGE_STRUCT = struct.Struct("<QQIQ")  # write_seq(24)..valid_seq_floor(44)
_FRAME_BODY_STRUCT = struct.Struct(f"<QqiHHQf{PLATONIC_KEY_BYTES}sI")
_FRAME_TAIL_STRUCT = struct.Struct("<I20s")
_ZERO_12 = b"\x00" * 12
_ZERO_20 = b"\x00" * 20

assert _HEADER_STRUCT.size == PLATONIC_HEADER_SIZE
assert _FRAME_BODY_STRUCT.size == PLATONIC_CRC_OFFSET
assert _FRAME_BODY_STRUCT.size + _FRAME_TAIL_STRUCT.size == PLATONIC_FRAME_SIZE


class PlatonicTapRing:
    """Lock-free POSIX ``/dev/shm`` ring buffer for 256-D ``bf16`` Strata latent keys."""

    def __init__(
        self,
        name: str = "strata_platonic_tap",
        capacity: int = 256,
        d_model: int = 2048,
        layer_idx: int = 14,
        rank_k: int = 256,
        create: bool = True,
    ) -> None:
        shm_name = name.lstrip("/")
        if not shm_name:
            raise ValueError("SharedMemory name must be non-empty.")
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if rank_k != PLATONIC_RANK_K:
            raise ValueError(f"rank_k must be {PLATONIC_RANK_K}, got {rank_k}")

        self.name = shm_name
        self._closed = False

        if create:
            total_size = PLATONIC_HEADER_SIZE + capacity * PLATONIC_FRAME_SIZE
            try:
                self._shm = SharedMemory(name=shm_name, create=True, size=total_size)
            except FileExistsError:
                stale = SharedMemory(name=shm_name, create=False)
                stale.close()
                stale.unlink()
                self._shm = SharedMemory(name=shm_name, create=True, size=total_size)

            self.capacity = capacity
            self.d_model = d_model
            self.layer_idx = layer_idx
            self.rank_k = rank_k

            self._mv = memoryview(self._shm.buf)
            self._base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf, 0))
            ctypes.memset(self._base_addr, 0, total_size)
            _HEADER_STRUCT.pack_into(
                self._shm.buf,
                0,
                PLATONIC_TAP_MAGIC,
                PLATONIC_TAP_VERSION,
                capacity,
                d_model,
                layer_idx,
                rank_k,
                0,
                0,
                0,
                0,
                _ZERO_12,
            )
        else:
            try:
                self._shm = SharedMemory(name=shm_name, create=False, track=False)
            except TypeError:
                self._shm = SharedMemory(name=shm_name, create=False)
                from multiprocessing import resource_tracker

                try:
                    resource_tracker.unregister(self._shm._name, "shared_memory")
                except Exception:
                    pass
            self._mv = memoryview(self._shm.buf)
            self._base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf, 0))
            (
                magic,
                version,
                cap,
                hdr_d_model,
                hdr_layer_idx,
                hdr_rank_k,
                _,
                _,
                _,
                _,
                _,
            ) = _HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            if magic != PLATONIC_TAP_MAGIC or version != PLATONIC_TAP_VERSION:
                self._mv.release()
                self._shm.close()
                raise RuntimeError(
                    f"Invalid PlatonicTapRing header (magic={magic:#x}, version={version})"
                )
            if cap <= 0 or hdr_rank_k != PLATONIC_RANK_K:
                self._mv.release()
                self._shm.close()
                raise RuntimeError(
                    f"Unsupported PlatonicTapRing geometry (capacity={cap}, rank_k={hdr_rank_k})"
                )
            expected_size = PLATONIC_HEADER_SIZE + cap * PLATONIC_FRAME_SIZE
            if self._shm.size < expected_size:
                self._mv.release()
                self._shm.close()
                raise RuntimeError(
                    f"SharedMemory size {self._shm.size} < expected {expected_size}"
                )
            self.capacity = cap
            self.d_model = hdr_d_model
            self.layer_idx = hdr_layer_idx
            self.rank_k = hdr_rank_k

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PlatonicTapRing is closed.")

    def _read_seq_state(self) -> tuple[int, int, int, int]:
        """Return ``(write_seq, barge_epoch, flags, valid_seq_floor)``."""
        return _HEADER_BARGE_STRUCT.unpack_from(self._shm.buf, 24)

    @property
    def write_seq(self) -> int:
        """Current monotonically increasing write counter."""
        self._ensure_open()
        w_seq, _, _, _ = self._read_seq_state()
        return int(w_seq)

    @property
    def barge_epoch(self) -> int:
        """Current barge-in invalidation epoch."""
        self._ensure_open()
        _, epoch, _, _ = self._read_seq_state()
        return int(epoch)

    @property
    def flags(self) -> int:
        """Current header flags bitmask."""
        self._ensure_open()
        _, _, hdr_flags, _ = self._read_seq_state()
        return int(hdr_flags)

    def _slot_offset(self, frame_seq: int) -> int:
        return PLATONIC_HEADER_SIZE + (frame_seq % self.capacity) * PLATONIC_FRAME_SIZE

    def publish_frame(
        self,
        seq_id: int,
        token_idx: int,
        token_id: int,
        vec_256: np.ndarray | list[float],
        residual_norm: float = 1.0,
        flags: int = 0,
    ) -> int:
        """Pack ``vec_256`` to IEEE bfloat16, compute CRC-32, and publish a frame.

        Returns the 0-based ring sequence number assigned to the written frame.
        """
        self._ensure_open()
        bf16_bytes = pack_platonic_key_bf16(vec_256)
        write_seq, barge_epoch, hdr_flags, _ = self._read_seq_state()
        slot_off = self._slot_offset(write_seq)
        now_ns = time.monotonic_ns()

        _FRAME_BODY_STRUCT.pack_into(
            self._shm.buf,
            slot_off,
            int(seq_id),
            int(token_idx),
            int(token_id),
            self.layer_idx,
            self.rank_k,
            now_ns,
            float(residual_norm),
            bf16_bytes,
            int(flags),
        )
        crc = zlib.crc32(self._mv[slot_off : slot_off + PLATONIC_CRC_OFFSET]) & 0xFFFFFFFF
        _FRAME_TAIL_STRUCT.pack_into(
            self._shm.buf,
            slot_off + PLATONIC_CRC_OFFSET,
            crc,
            _ZERO_20,
        )

        new_flags = hdr_flags & ~PLATONIC_HEADER_FLAG_BARGE_INVALIDATED
        _HEADER_SEQ_STRUCT.pack_into(
            self._shm.buf,
            24,
            write_seq + 1,
            barge_epoch,
            new_flags,
        )
        return int(write_seq)

    def _decode_slot(
        self,
        frame_seq: int,
        epoch_before: int,
        verify_crc: bool,
    ) -> dict[str, Any] | None:
        """Read and decode a single ring slot with torn-read and CRC-32 checks."""
        slot_off = self._slot_offset(frame_seq)
        raw = bytes(self._mv[slot_off : slot_off + PLATONIC_FRAME_SIZE])

        w_after, epoch_after, _, valid_floor_after = self._read_seq_state()
        if (
            epoch_after != epoch_before
            or frame_seq < valid_floor_after
            or w_after - frame_seq > self.capacity
        ):
            return None

        (
            seq_id,
            token_idx,
            token_id,
            layer_idx,
            rank_k,
            monotonic_ns,
            residual_norm,
            bf16_raw,
            frame_flags,
        ) = _FRAME_BODY_STRUCT.unpack_from(raw, 0)
        (crc_stored,) = struct.unpack_from("<I", raw, PLATONIC_CRC_OFFSET)
        crc_calc = zlib.crc32(memoryview(raw)[:PLATONIC_CRC_OFFSET]) & 0xFFFFFFFF
        crc_ok = crc_calc == crc_stored

        if verify_crc and not crc_ok:
            return None

        coords = unpack_platonic_key_bf16(bf16_raw)
        now_ns = time.monotonic_ns()
        latency_us = max(0.0, (now_ns - monotonic_ns) / 1_000.0)
        return {
            "seq_id": int(seq_id),
            "token_idx": int(token_idx),
            "token_id": int(token_id),
            "layer_idx": int(layer_idx),
            "rank_k": int(rank_k),
            "monotonic_ns": int(monotonic_ns),
            "residual_norm": float(residual_norm),
            "coords": coords,
            "flags": int(frame_flags),
            "crc32": int(crc_stored),
            "crc_ok": bool(crc_ok),
            "latency_us": float(latency_us),
        }

    def read_latest(self, verify_crc: bool = True) -> dict[str, Any] | None:
        """Read the newest valid frame in the ring, or ``None`` if empty/invalid."""
        self._ensure_open()
        for _ in range(2):
            write_seq, epoch, _, valid_floor = self._read_seq_state()
            if write_seq <= valid_floor or write_seq <= 0:
                return None
            decoded = self._decode_slot(write_seq - 1, epoch, verify_crc=verify_crc)
            if decoded is not None:
                return decoded
        return None

    def read_for_seq(
        self,
        seq_id: int,
        min_token_idx: int = 0,
        verify_crc: bool = True,
    ) -> list[dict[str, Any]]:
        """Read all valid frames matching ``seq_id`` with ``token_idx >= min_token_idx``."""
        self._ensure_open()
        write_seq, epoch, _, valid_floor = self._read_seq_state()
        if write_seq <= valid_floor or write_seq <= 0:
            return []

        start_seq = max(valid_floor, write_seq - self.capacity, 0)
        out: list[dict[str, Any]] = []
        for frame_seq in range(start_seq, write_seq):
            decoded = self._decode_slot(frame_seq, epoch, verify_crc=verify_crc)
            if decoded is None:
                continue
            if decoded["seq_id"] == seq_id and decoded["token_idx"] >= min_token_idx:
                out.append(decoded)
        return out

    def flush_barge_in(self) -> float:
        """Increment ``barge_epoch`` and invalidate active ring contents in ``< 0.5 ms``.

        Returns elapsed flush duration in milliseconds.
        """
        self._ensure_open()
        t0_ns = time.perf_counter_ns()
        write_seq, epoch, hdr_flags, _ = self._read_seq_state()
        new_flags = hdr_flags | PLATONIC_HEADER_FLAG_BARGE_INVALIDATED
        _HEADER_BARGE_STRUCT.pack_into(
            self._shm.buf,
            24,
            write_seq,
            epoch + 1,
            new_flags,
            write_seq,
        )
        # Zero populated slots when bounded so stale bytes are cleared without breaking < 0.5 ms SLA.
        if write_seq > 0 and self.capacity <= 4096:
            ctypes.memset(
                self._base_addr + PLATONIC_HEADER_SIZE,
                0,
                min(write_seq, self.capacity) * PLATONIC_FRAME_SIZE,
            )
        return (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    def benchmark_ring(self, n_frames: int = 1000) -> dict[str, float]:
        """Measure ``publish_frame`` + ``read_latest`` roundtrip latency over ``n_frames``."""
        self._ensure_open()
        if n_frames <= 0:
            raise ValueError(f"n_frames must be positive, got {n_frames}")

        rng = np.random.default_rng(42)
        vecs = rng.standard_normal((min(n_frames, 64), PLATONIC_RANK_K)).astype(np.float32)
        latencies_us = np.empty(n_frames, dtype=np.float64)
        crc_ok_count = 0

        for i in range(n_frames):
            vec = vecs[i % len(vecs)]
            t0_ns = time.perf_counter_ns()
            self.publish_frame(
                seq_id=1,
                token_idx=i,
                token_id=100 + (i % 1000),
                vec_256=vec,
                residual_norm=1.0,
                flags=PLATONIC_FLAG_NONE,
            )
            got = self.read_latest(verify_crc=True)
            t1_ns = time.perf_counter_ns()
            latencies_us[i] = (t1_ns - t0_ns) / 1_000.0
            if got is not None and got["crc_ok"] and got["token_idx"] == i:
                crc_ok_count += 1

        return {
            "n_frames": float(n_frames),
            "mean_us": float(np.mean(latencies_us)),
            "p50_us": float(np.percentile(latencies_us, 50)),
            "p95_us": float(np.percentile(latencies_us, 95)),
            "crc_pass_rate": float(crc_ok_count / n_frames),
        }

    def close(self, unlink: bool = False) -> None:
        """Close the shared-memory handle and optionally unlink ``/dev/shm`` backing."""
        if not self._closed:
            self._mv.release()
            self._shm.close()
            self._closed = True
        if unlink:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> PlatonicTapRing:
        return self

    def __exit__(self, *_: object) -> None:
        self.close(unlink=False)


__all__ = [
    "PLATONIC_COORDS_OFFSET",
    "PLATONIC_CRC_OFFSET",
    "PLATONIC_FLAG_EOS",
    "PLATONIC_FLAG_MTP_DRAFT",
    "PLATONIC_FLAG_NONE",
    "PLATONIC_FLAG_PREFILL",
    "PLATONIC_FLAG_RESUMED",
    "PLATONIC_FLAG_SINK_TOKEN",
    "PLATONIC_FRAME_SIZE",
    "PLATONIC_HEADER_FLAG_BARGE_INVALIDATED",
    "PLATONIC_HEADER_SIZE",
    "PLATONIC_RANK_K",
    "PLATONIC_TAP_MAGIC",
    "PLATONIC_TAP_VERSION",
    "PlatonicTapFrame",
    "PlatonicTapHeader",
    "PlatonicTapRing",
]
