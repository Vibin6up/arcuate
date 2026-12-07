"""Unit tests and /dev/shm microbenchmark for 512-byte Platonic keys on ShmAvatarBus."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import time
import uuid

import numpy as np
import pytest

from arcuate.shm_bus import (
    PCM_24K_SAMPLES,
    PLATONIC_KEY_BYTES,
    PLATONIC_KEY_DIM,
    AvatarConditioningFrame,
    DialogueState,
    ShmAvatarBus,
    pack_platonic_key_bf16,
    unpack_platonic_key_bf16,
)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    if denom == 0.0:
        return 1.0 if np.allclose(a64, b64) else 0.0
    return float(np.dot(a64, b64) / denom)


def test_pack_and_unpack_platonic_key_bf16_accuracy_and_validation() -> None:
    """Verify exact 512-byte bf16 packing, RNE rounding, and >0.9999 cosine fidelity."""
    assert PLATONIC_KEY_DIM == 256
    assert PLATONIC_KEY_BYTES == 512

    rng = np.random.default_rng(42)
    for _ in range(10):
        vec = rng.standard_normal(PLATONIC_KEY_DIM).astype(np.float32)
        packed = pack_platonic_key_bf16(vec)
        assert isinstance(packed, bytes)
        assert len(packed) == 512

        unpacked = unpack_platonic_key_bf16(packed)
        assert unpacked.dtype == np.float32
        assert unpacked.shape == (PLATONIC_KEY_DIM,)
        assert _cosine_similarity(vec, unpacked) > 0.9999

    # Verify IEEE-754 round-to-nearest-even (RNE) bit behavior on exact ties.
    tie_vec = np.zeros(PLATONIC_KEY_DIM, dtype=np.float32)
    tie_u32 = np.array([0x3F808000, 0x3F818000, 0xC0200000], dtype=np.uint32)
    tie_vec[:3] = tie_u32.view(np.float32)
    packed_tie = pack_platonic_key_bf16(tie_vec)
    u16_tie = np.frombuffer(packed_tie, dtype="<u2")
    assert u16_tie[0] == 0x3F80  # ties to even (LSB=0)
    assert u16_tie[1] == 0x3F82  # ties to even (LSB=1 -> rounds up)
    assert u16_tie[2] == 0xC020  # -2.5 exact in bf16

    with pytest.raises(ValueError):
        pack_platonic_key_bf16(np.zeros(128, dtype=np.float32))
    with pytest.raises(ValueError):
        unpack_platonic_key_bf16(b"\x00" * 511)


def test_shm_bus_platonic_roundtrip_attach_and_barge_in() -> None:
    """Verify producer/consumer /dev/shm Platonic key roundtrip, wraparound, and flush."""
    expected_frame_size = 8 + 8 + 8 + 1 + 1920 * 2 + 1280 * 4 + 12 * 4 + 8 * 2
    assert ctypes.sizeof(AvatarConditioningFrame) == expected_frame_size

    bus_name = f"arcuate_platonic_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    shm_path = Path("/dev/shm") / bus_name
    writer = ShmAvatarBus(name=bus_name, capacity_frames=4, create=True)
    reader = ShmAvatarBus(name=bus_name, create=False)

    rng = np.random.default_rng(123)
    pcm = np.zeros(PCM_24K_SAMPLES, dtype=np.float32)
    try:
        assert shm_path.exists()
        assert reader.read_platonic_key(0) is None
        assert reader.read_platonic_key(-1) is None

        # Frame 0: pushed inline via push_frame(..., platonic_key=...)
        k0 = rng.standard_normal(PLATONIC_KEY_DIM).astype(np.float32)
        pushed0 = writer.push_frame(
            pcm_24k=pcm,
            dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER,
            platonic_key=k0,
        )
        assert pushed0.has_platonic_key is True
        assert pushed0.platonic_key is not None

        f0 = reader.read_frame(0)
        assert f0.has_platonic_key is True
        assert f0["has_platonic_key"] is True
        assert f0.platonic_key is not None
        assert f0["platonic_key"] is not None
        assert _cosine_similarity(k0, f0.platonic_key) > 0.9999
        np.testing.assert_array_equal(f0.platonic_key, unpack_platonic_key_bf16(pack_platonic_key_bf16(k0)))
        np.testing.assert_array_equal(reader.read_platonic_key(0), f0.platonic_key)

        # Frame 1: pushed without platonic_key, then attached via push_platonic_key
        writer.push_frame(pcm_24k=pcm, dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER)
        f1_before = reader.read_frame(1)
        assert f1_before.has_platonic_key is False
        assert f1_before.platonic_key is None
        assert reader.read_platonic_key(1) is None

        k1 = rng.standard_normal(PLATONIC_KEY_DIM).astype(np.float32)
        writer.push_platonic_key(1, k1)
        f1_after = reader.read_frame(1)
        assert f1_after.has_platonic_key is True
        assert f1_after.platonic_key is not None
        assert _cosine_similarity(k1, f1_after.platonic_key) > 0.9999
        np.testing.assert_array_equal(reader.read_platonic_key(1), f1_after.platonic_key)

        # Wrap around capacity=4 without platonic_key on slot 0 (frame_idx=4) -> no stale key leak.
        writer.push_frame(pcm_24k=pcm, dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER)
        writer.push_frame(pcm_24k=pcm, dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER)
        writer.push_frame(pcm_24k=pcm, dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER)
        assert reader.latest_index() == 4
        assert reader.read_platonic_key(0) is None
        f4 = reader.read_frame(4)
        assert f4.has_platonic_key is False
        assert f4.platonic_key is None
        assert reader.read_platonic_key(4) is None

        # Attach key to frame 4, then flush on barge-in -> must invalidate stale keys cleanly.
        k4 = rng.standard_normal(PLATONIC_KEY_DIM).astype(np.float32)
        writer.push_platonic_key(4, k4)
        assert reader.read_platonic_key(4) is not None

        flush_ms = writer.flush_on_barge_in()
        assert flush_ms < 5.0
        assert reader.barge_in_epoch == 1
        assert reader.read_platonic_key(4) is None
        assert reader.read_platonic_key(1) is None
        flushed_f4 = reader.read_frame(4)
        assert flushed_f4.has_platonic_key is False
        assert flushed_f4.platonic_key is None

        # Post-barge-in writes in new epoch succeed cleanly.
        k5 = rng.standard_normal(PLATONIC_KEY_DIM).astype(np.float32)
        writer.push_frame(
            pcm_24k=pcm,
            dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER,
            platonic_key=k5,
        )
        f5 = reader.read_frame(5)
        assert f5.has_platonic_key is True
        assert f5.platonic_key is not None
        assert _cosine_similarity(k5, f5.platonic_key) > 0.9999
    finally:
        reader.close(unlink=False)
        writer.close(unlink=True)
        assert not shm_path.exists()


def test_shm_bus_platonic_roundtrip_latency_microbenchmark() -> None:
    """Verify <0.05 ms mean push_platonic_key + read_platonic_key roundtrip in /dev/shm."""
    bus_name = f"arcuate_platonic_bench_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    writer = ShmAvatarBus(name=bus_name, capacity_frames=128, create=True)
    reader = ShmAvatarBus(name=bus_name, create=False)
    vec = np.random.default_rng(7).standard_normal(PLATONIC_KEY_DIM).astype(np.float32)
    try:
        # Warmup
        for i in range(64):
            writer.push_platonic_key(i, vec)
            out = reader.read_platonic_key(i)
            assert out is not None

        iters = 1000
        t0 = time.perf_counter_ns()
        for i in range(iters):
            writer.push_platonic_key(i, vec)
            out = reader.read_platonic_key(i)
            assert out is not None
        elapsed_ns = time.perf_counter_ns() - t0
        mean_ms = (elapsed_ns / iters) / 1_000_000.0
        assert mean_ms < 0.05, f"Expected < 0.05 ms mean roundtrip, got {mean_ms:.5f} ms"
    finally:
        reader.close(unlink=False)
        writer.close(unlink=True)
