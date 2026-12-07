"""Unit tests for Zero-Copy PlatonicTapRing and offline Strata tap patch."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import uuid

import numpy as np
import pytest

from arcuate.platonic.shm_tap_ring import (
    PLATONIC_COORDS_OFFSET,
    PLATONIC_CRC_OFFSET,
    PLATONIC_FLAG_MTP_DRAFT,
    PLATONIC_FLAG_SINK_TOKEN,
    PLATONIC_FRAME_SIZE,
    PLATONIC_HEADER_SIZE,
    PLATONIC_RANK_K,
    PLATONIC_TAP_MAGIC,
    PLATONIC_TAP_VERSION,
    PlatonicTapFrame,
    PlatonicTapHeader,
    PlatonicTapRing,
)


def _unique_shm_name(prefix: str = "test_platonic_tap") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def test_ctypes_abi_sizes_and_offsets() -> None:
    """Header must be 64 B and Frame must be 576 B (9x64 B) with crc32 at 552."""
    assert ctypes.sizeof(PlatonicTapHeader) == 64
    assert ctypes.sizeof(PlatonicTapFrame) == 576
    assert PLATONIC_HEADER_SIZE == 64
    assert PLATONIC_FRAME_SIZE == 576
    assert PlatonicTapFrame.bf16_coords.offset == PLATONIC_COORDS_OFFSET == 36
    assert PlatonicTapFrame.crc32.offset == PLATONIC_CRC_OFFSET == 552
    assert PLATONIC_TAP_MAGIC == 0x504C41545F544150
    assert PLATONIC_TAP_VERSION == 1


def test_producer_consumer_attach_and_read_for_seq() -> None:
    """Producer (create=True) and consumer (create=False) exchange bf16 frames."""
    shm_name = _unique_shm_name()
    rng = np.random.default_rng(7)
    producer = PlatonicTapRing(
        name=shm_name,
        capacity=16,
        d_model=2048,
        layer_idx=14,
        rank_k=256,
        create=True,
    )
    consumer = PlatonicTapRing(name=shm_name, create=False)
    try:
        assert consumer.capacity == 16
        assert consumer.d_model == 2048
        assert consumer.layer_idx == 14
        assert consumer.rank_k == 256
        assert consumer.read_latest() is None

        vecs: list[np.ndarray] = []
        for idx in range(5):
            vec = rng.standard_normal(PLATONIC_RANK_K).astype(np.float32)
            vecs.append(vec)
            flags = PLATONIC_FLAG_SINK_TOKEN if idx == 0 else PLATONIC_FLAG_MTP_DRAFT
            seq_num = producer.publish_frame(
                seq_id=101,
                token_idx=idx,
                token_id=500 + idx,
                vec_256=vec,
                residual_norm=float(10.0 + idx),
                flags=flags,
            )
            assert seq_num == idx

        # Publish a frame for a different sequence ID to test filtering.
        vec_other = rng.standard_normal(PLATONIC_RANK_K).astype(np.float32)
        producer.publish_frame(
            seq_id=202,
            token_idx=0,
            token_id=999,
            vec_256=vec_other,
            residual_norm=4.5,
            flags=0,
        )

        latest = consumer.read_latest(verify_crc=True)
        assert latest is not None
        assert latest["seq_id"] == 202
        assert latest["token_idx"] == 0
        assert latest["token_id"] == 999
        assert latest["crc_ok"] is True
        assert latest["latency_us"] >= 0.0
        assert latest["coords"].shape == (256,)
        assert latest["coords"].dtype == np.float32
        cos_other = float(
            np.dot(latest["coords"], vec_other)
            / (np.linalg.norm(latest["coords"]) * np.linalg.norm(vec_other))
        )
        assert cos_other > 0.9999

        seq_frames = consumer.read_for_seq(seq_id=101, min_token_idx=2, verify_crc=True)
        assert [f["token_idx"] for f in seq_frames] == [2, 3, 4]
        for f in seq_frames:
            ref = vecs[f["token_idx"]]
            cos = float(np.dot(f["coords"], ref) / (np.linalg.norm(f["coords"]) * np.linalg.norm(ref)))
            assert cos > 0.9999
            assert f["crc_ok"] is True
            assert f["residual_norm"] == pytest.approx(10.0 + f["token_idx"], rel=1e-5)
    finally:
        consumer.close(unlink=False)
        producer.close(unlink=True)


def test_crc32_integrity_and_corruption_detection() -> None:
    """Corrupting payload bytes in /dev/shm must trigger CRC-32 rejection."""
    shm_name = _unique_shm_name()
    ring = PlatonicTapRing(name=shm_name, capacity=8, create=True)
    consumer = PlatonicTapRing(name=shm_name, create=False)
    try:
        vec0 = np.ones(PLATONIC_RANK_K, dtype=np.float32)
        vec1 = np.full(PLATONIC_RANK_K, 2.0, dtype=np.float32)
        ring.publish_frame(seq_id=7, token_idx=0, token_id=11, vec_256=vec0)
        ring.publish_frame(seq_id=7, token_idx=1, token_id=12, vec_256=vec1)

        assert consumer.read_latest(verify_crc=True) is not None

        # Corrupt one byte in slot 1's bf16_coords region inside shared memory.
        slot1_coord_off = PLATONIC_HEADER_SIZE + 1 * PLATONIC_FRAME_SIZE + PLATONIC_COORDS_OFFSET
        ring._shm.buf[slot1_coord_off] ^= 0xFF

        assert consumer.read_latest(verify_crc=True) is None
        unchecked = consumer.read_latest(verify_crc=False)
        assert unchecked is not None
        assert unchecked["crc_ok"] is False

        # read_for_seq(verify_crc=True) should skip corrupted slot 1 and still return slot 0.
        valid_frames = consumer.read_for_seq(seq_id=7, verify_crc=True)
        assert len(valid_frames) == 1
        assert valid_frames[0]["token_idx"] == 0
        assert valid_frames[0]["crc_ok"] is True
    finally:
        consumer.close(unlink=False)
        ring.close(unlink=True)


def test_flush_barge_in_invalidates_ring_under_sla() -> None:
    """flush_barge_in increments barge_epoch and invalidates all frames in < 0.5 ms."""
    shm_name = _unique_shm_name()
    producer = PlatonicTapRing(name=shm_name, capacity=256, create=True)
    consumer = PlatonicTapRing(name=shm_name, create=False)
    try:
        vec = np.linspace(-1.0, 1.0, PLATONIC_RANK_K, dtype=np.float32)
        for i in range(10):
            producer.publish_frame(seq_id=1, token_idx=i, token_id=100 + i, vec_256=vec)

        assert consumer.barge_epoch == 0
        assert consumer.read_latest() is not None

        elapsed_ms = producer.flush_barge_in()
        assert elapsed_ms < 0.5
        assert consumer.barge_epoch == 1
        assert consumer.read_latest() is None
        assert consumer.read_for_seq(seq_id=1) == []

        # New turn after barge-in resumes cleanly.
        producer.publish_frame(seq_id=2, token_idx=0, token_id=200, vec_256=vec)
        latest = consumer.read_latest()
        assert latest is not None
        assert latest["seq_id"] == 2
        assert latest["token_idx"] == 0
        assert latest["crc_ok"] is True
    finally:
        consumer.close(unlink=False)
        producer.close(unlink=True)


def test_ring_benchmark_1000_frames() -> None:
    """1,000-frame publish+read roundtrip benchmark achieves mean < 100 us and 100% CRC."""
    shm_name = _unique_shm_name()
    ring = PlatonicTapRing(name=shm_name, capacity=256, create=True)
    try:
        stats = ring.benchmark_ring(n_frames=1000)
        assert stats["n_frames"] == 1000.0
        assert stats["crc_pass_rate"] == 1.0
        assert stats["mean_us"] < 100.0
        assert stats["p50_us"] > 0.0
        assert stats["p95_us"] >= stats["p50_us"]
    finally:
        ring.close(unlink=True)


def test_offline_strata_patch_exists_and_is_valid_unified_diff() -> None:
    """Verify standalone C++/CUDA offline patch exists and is a well-formed unified diff."""
    repo_root = Path(__file__).resolve().parents[1]
    patch_path = repo_root / "side-projects" / "Platonic-Sensory-Mesh" / "strata_platonic_tap_offline.patch"
    assert patch_path.is_file()
    text = patch_path.read_text(encoding="utf-8")
    assert len(text) > 1000

    # Valid unified diff markers & hunk headers
    minus_headers = re.findall(r"^--- a/.+$", text, flags=re.MULTILINE)
    plus_headers = re.findall(r"^\+\+\+ b/.+$", text, flags=re.MULTILINE)
    hunk_headers = re.findall(r"^@@ -\d+,\d+ \+\d+,\d+ @@", text, flags=re.MULTILINE)
    assert len(minus_headers) >= 3
    assert len(minus_headers) == len(plus_headers)
    assert len(hunk_headers) >= 6

    # Key required offline tap symbols and flags
    for required_token in (
        "--platonic-shm",
        "--platonic-proj",
        "0.35",
        "cudaMemcpyAsync",
        "PlatonicTapHeader",
        "PlatonicTapFrame",
        "0x504C41545F544150ULL",
    ):
        assert required_token in text
