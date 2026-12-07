"""5-Class Real-Human WavLM-base-plus Ear-to-Brain Platonic Bridge (Sprint 14 Track 2).

Addresses Sprint 11's phonetic-invariance finding and the live microphone false-'sad'
gap by replacing 4-class synthetic TTS FFT features with:
1. ``microsoft/wavlm-base-plus`` mid/late residual block pooling (non-silent frame
   mean + std concatenated with normalized 12-D prosody -> ``1548``-D features).
2. Explicit **5 conversational classes** including ``neutral``:
   ``("neutral", "warm", "excited", "urgent", "sad")`` trained & evaluated on
   real human actors from ``AbstractTTS/RAVDESS`` under a strict unseen-speaker split
   (18 training actors 01..18 -> 6 completely unseen test actors 19..24).
3. Whitened Procrustes alignment into ``Qwen4-35B-A3B`` Layer-24 ``256``-D
   ``bfloat16`` Platonic wire packets (``512`` bytes + CRC-32), paired with a
   neutral-prior calibrated linear head over the decoded ``512``-B packet and
   per-speaker 3-shot ``PersonalVoiceCalibrator`` adaptation.

CLI:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python \\
        -m arcuate.platonic.wavlm_ear_bridge --out-dir results/sprint14_paper
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import gc
import io
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any
import zlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import soundfile as sf
import torch
import torch.nn.functional as F

from arcuate.platonic.ear_to_brain_bridge import _fast_numpy_prosody_and_spectrum
from arcuate.platonic.procrustes import WhitenedPlatonicMap, fit_whitened_procrustes
from arcuate.platonic.whisper_ear_bridge import (
    PersonalVoiceCalibrator,
    pack_ear_key_bf16,
    unpack_ear_key_bf16,
)
from arcuate.shm_bus import PLATONIC_KEY_BYTES, PLATONIC_KEY_DIM

logger = logging.getLogger(__name__)

WAVLM_MODEL_ID = "microsoft/wavlm-base-plus"
WAVLM_HIDDEN_DIM = 768
PROSODY_FEAT_DIM = 12
WAVLM_SAMPLE_RATE = 16000

WAVLM_AFFECT_LABELS: tuple[str, ...] = (
    "neutral",
    "warm",
    "excited",
    "urgent",
    "sad",
)

RAVDESS_TO_5CLASS: dict[str, str] = {
    "neutral": "neutral",
    "calm": "warm",
    "happy": "excited",
    "angry": "urgent",
    "sad": "sad",
}

RAVDESS_TRAIN_ACTORS: tuple[str, ...] = tuple(f"Actor{i:02d}" for i in range(1, 19))
RAVDESS_TEST_ACTORS: tuple[str, ...] = tuple(f"Actor{i:02d}" for i in range(19, 25))
CANDIDATE_WAVLM_LAYERS: tuple[int, ...] = (3, 6, 9, 12)
CANDIDATE_LAYER_SETS: tuple[tuple[int, ...], ...] = (
    (6,),
    (9,),
    (12,),
    (6, 9, 12),
    (3, 6, 9, 12),
)

DEFAULT_OUT_DIR = Path("results/sprint14_paper")
DEFAULT_TAP_PATH = Path("results/sprint10_13/strata_35b_taps.stap")
DEFAULT_PROJ_PATH = Path("results/sprint10_13/strata_35b_proj_2048x256.bf16.bin")

_MOCK_WAVLM_OFFSETS: dict[str, tuple[float, float]] = {
    # (pitch/energy direction, spectral/arousal direction)
    "neutral": (0.00, 0.00),
    "warm": (-0.45, 0.65),
    "excited": (1.15, 0.85),
    "urgent": (0.95, -0.95),
    "sad": (-1.15, -0.80),
}


def _resample_audio(pcm: np.ndarray, src_sr: int, dst_sr: int = WAVLM_SAMPLE_RATE) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = arr.reshape(-1)
    if src_sr == dst_sr or src_sr <= 0 or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    return np.ascontiguousarray(resample_poly(arr, up, down).astype(np.float32))


def _apply_neutral_prior(
    probs: np.ndarray,
    affect_labels: Sequence[str],
    *,
    neutral_min_prob: float,
    expressive_min_margin: float,
) -> tuple[str, float]:
    """Bias uncertain predictions toward ``neutral`` to suppress false affect hallucinations."""
    labels = list(affect_labels)
    if "neutral" not in labels:
        best_i = int(np.argmax(probs))
        return labels[best_i], float(probs[best_i])

    neutral_idx = labels.index("neutral")
    sorted_idx = np.argsort(probs)[::-1]
    top_i = int(sorted_idx[0])
    second_i = int(sorted_idx[1]) if len(sorted_idx) > 1 else top_i
    top_prob = float(probs[top_i])
    neutral_prob = float(probs[neutral_idx])
    margin = top_prob - float(probs[second_i]) if second_i != top_i else top_prob

    if top_i != neutral_idx and (
        neutral_prob >= float(neutral_min_prob) and margin < float(expressive_min_margin)
    ):
        return "neutral", neutral_prob
    return labels[top_i], top_prob


@dataclass
class WavLMEarChart:
    """5-Class WavLM Ear-to-Brain Platonic Chart (`512`-B `bf16` packet + neutral-prior head)."""

    platonic_map: WhitenedPlatonicMap
    basis_b: torch.Tensor
    enc_proj: torch.Tensor
    packet_rank: int
    feat_mean: torch.Tensor
    feat_std: torch.Tensor
    emotion_centroids: dict[str, torch.Tensor]
    feature_emotion_offsets: dict[str, torch.Tensor]
    probe_coef: torch.Tensor
    probe_intercept: torch.Tensor
    selected_layers: tuple[int, ...] = (6, 9, 12)
    affect_labels: tuple[str, ...] = WAVLM_AFFECT_LABELS
    model_id: str = WAVLM_MODEL_ID
    feat_dim: int = WAVLM_HIDDEN_DIM * 2 + PROSODY_FEAT_DIM
    target_dim: int = PLATONIC_KEY_DIM
    neutral_min_prob: float = 0.28
    expressive_min_margin: float = 0.14
    temperature: float = 0.18
    wire_bytes: int = PLATONIC_KEY_BYTES

    @classmethod
    def fit(
        cls,
        features_train: torch.Tensor | np.ndarray,
        targets_train: torch.Tensor | np.ndarray,
        emotions_train: Sequence[str],
        *,
        selected_layers: Sequence[int] = (6, 9, 12),
        affect_labels: Sequence[str] = WAVLM_AFFECT_LABELS,
        alpha: float = 0.5,
        gamma: float = 5e-2,
        probe_c: float = 0.35,
        neutral_min_prob: float = 0.28,
        expressive_min_margin: float = 0.14,
        max_rank: int = PLATONIC_KEY_DIM,
        model_id: str = WAVLM_MODEL_ID,
    ) -> WavLMEarChart:
        """Fit Whitened Procrustes + PCA256 map and 512-B packet probe strictly on train."""
        f32 = torch.as_tensor(features_train, dtype=torch.float32).detach().cpu()
        t32 = torch.as_tensor(targets_train, dtype=torch.float32).detach().cpu()
        if f32.ndim != 2 or t32.ndim != 2:
            raise ValueError("features_train and targets_train must be 2D matrices")
        n_train, feat_dim = f32.shape
        n_tgt, target_dim = t32.shape
        if n_train != n_tgt or n_train != len(emotions_train):
            raise ValueError("Sample counts of features, targets, and emotions must match")

        feat_mean = f32.mean(dim=0)
        feat_std = f32.std(dim=0, unbiased=False).clamp_min(1e-4)
        f_norm = (f32 - feat_mean) / feat_std

        eff_rank = min(int(max_rank), int(n_train), int(feat_dim), int(target_dim))
        platonic_map = fit_whitened_procrustes(
            f_norm,
            t32,
            alpha=alpha,
            gamma=gamma,
            rank=eff_rank,
            dtype=torch.float64,
        )

        t64 = t32.to(dtype=torch.float64)
        mu_b = t64.mean(dim=0)
        _, _, vh_b = torch.linalg.svd(t64 - mu_b, full_matrices=False)
        basis_b = vh_b[:eff_rank, :].T.contiguous()
        enc_proj = (platonic_map.operator.to(dtype=torch.float64) @ basis_b).contiguous()

        label_tuple = tuple(affect_labels)
        emo_list = [str(e) for e in emotions_train]
        emotion_centroids: dict[str, torch.Tensor] = {}
        feature_emotion_offsets: dict[str, torch.Tensor] = {}
        for emo in label_tuple:
            idxs = [i for i, lbl in enumerate(emo_list) if lbl == emo]
            if not idxs:
                raise ValueError(f"No training examples found for affect label {emo!r}")
            emotion_centroids[emo] = (t64[idxs] - mu_b).mean(dim=0).to(dtype=torch.float32)
            feature_emotion_offsets[emo] = (f32[idxs].mean(dim=0) - feat_mean).to(dtype=torch.float32)

        chart = cls(
            platonic_map=platonic_map,
            basis_b=basis_b.to(dtype=torch.float32),
            enc_proj=enc_proj.to(dtype=torch.float32),
            packet_rank=eff_rank,
            feat_mean=feat_mean,
            feat_std=feat_std,
            emotion_centroids=emotion_centroids,
            feature_emotion_offsets=feature_emotion_offsets,
            probe_coef=torch.zeros((len(label_tuple), PLATONIC_KEY_DIM), dtype=torch.float32),
            probe_intercept=torch.zeros((len(label_tuple),), dtype=torch.float32),
            selected_layers=tuple(int(l) for l in selected_layers),
            affect_labels=label_tuple,
            model_id=str(model_id),
            feat_dim=int(feat_dim),
            target_dim=int(target_dim),
            neutral_min_prob=float(neutral_min_prob),
            expressive_min_margin=float(expressive_min_margin),
        )

        # Fit L2-regularized multinomial logistic probe directly on bf16-quantized wire packets.
        wire_vecs = np.stack(
            [unpack_ear_key_bf16(*chart.encode_packet_bytes(f32[i])) for i in range(n_train)],
            axis=0,
        )
        y_idx = np.asarray([label_tuple.index(lbl) for lbl in emo_list], dtype=np.int64)
        clf = LogisticRegression(
            C=float(probe_c),
            max_iter=600,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(wire_vecs, y_idx)
        chart.probe_coef = torch.from_numpy(clf.coef_.astype(np.float32))
        chart.probe_intercept = torch.from_numpy(clf.intercept_.astype(np.float32))
        return chart

    def encode_coords_256(self, feat: torch.Tensor | np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(feat, dtype=torch.float64).detach().cpu().reshape(-1)
        f_mean = self.feat_mean.to(dtype=torch.float64)
        f_std = self.feat_std.to(dtype=torch.float64)
        x_norm = (x - f_mean) / f_std
        mu_a = self.platonic_map.mu_a.detach().cpu().to(dtype=torch.float64)
        proj = self.enc_proj.detach().cpu().to(dtype=torch.float64)
        coords = ((x_norm - mu_a) @ proj).to(dtype=torch.float32)
        if coords.numel() == PLATONIC_KEY_DIM:
            return coords
        padded = torch.zeros(PLATONIC_KEY_DIM, dtype=torch.float32)
        padded[: self.packet_rank] = coords[: self.packet_rank]
        return padded

    def encode_packet_bytes(self, feat: torch.Tensor | np.ndarray) -> tuple[bytes, int]:
        coords_256 = self.encode_coords_256(feat)
        return pack_ear_key_bf16(coords_256)

    def decode_packet_bytes(
        self,
        packet_bytes: bytes | bytearray | memoryview,
        expected_crc32: int | None = None,
    ) -> tuple[torch.Tensor, np.ndarray]:
        coords_np = unpack_ear_key_bf16(packet_bytes, expected_crc32=expected_crc32)
        coords_256 = torch.from_numpy(coords_np).to(dtype=torch.float64)
        coords = coords_256[: self.packet_rank]
        mu_b = self.platonic_map.mu_b.detach().cpu().to(dtype=torch.float64)
        basis = self.basis_b.detach().cpu().to(dtype=torch.float64)
        reconstructed = (mu_b + coords @ basis.T).to(dtype=torch.float32)
        return reconstructed, coords_np

    def decode_affect_from_packet_bytes(
        self,
        packet_bytes: bytes | bytearray | memoryview,
        expected_crc32: int | None = None,
        *,
        mode: str = "probe",
        apply_neutral_prior: bool = True,
    ) -> tuple[str, float, dict[str, float]]:
        """Decode predicted 5-class affect from ``512``-B ``bf16`` packet."""
        b_hat, coords_np = self.decode_packet_bytes(packet_bytes, expected_crc32=expected_crc32)
        if mode == "centroid":
            mu_b = self.platonic_map.mu_b.detach().cpu().to(dtype=torch.float64)
            delta = b_hat.to(dtype=torch.float64) - mu_b
            sims = []
            for emo in self.affect_labels:
                cent = self.emotion_centroids[emo].detach().cpu().to(dtype=torch.float64)
                sims.append(
                    float(F.cosine_similarity(delta.unsqueeze(0), cent.unsqueeze(0), dim=-1, eps=1e-12).item())
                )
            temp = max(1e-3, float(self.temperature))
            probs = torch.softmax(torch.tensor(sims, dtype=torch.float64) / temp, dim=0).numpy()
        else:
            logits = (
                coords_np.astype(np.float64) @ self.probe_coef.numpy().astype(np.float64).T
                + self.probe_intercept.numpy().astype(np.float64)
            )
            logits -= np.max(logits)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l)

        prob_map = {emo: float(probs[i]) for i, emo in enumerate(self.affect_labels)}
        if apply_neutral_prior:
            best_emo, conf = _apply_neutral_prior(
                probs,
                self.affect_labels,
                neutral_min_prob=self.neutral_min_prob,
                expressive_min_margin=self.expressive_min_margin,
            )
        else:
            best_i = int(np.argmax(probs))
            best_emo = self.affect_labels[best_i]
            conf = float(probs[best_i])
        return best_emo, float(conf), prob_map

    def make_calibrator(self) -> PersonalVoiceCalibrator:
        return PersonalVoiceCalibrator(
            dim=self.feat_dim,
            base_mean=self.feat_mean,
            base_std=self.feat_std,
            base_emotion_offsets=self.feature_emotion_offsets,
        )


def save_wavlm_ear_chart(chart: WavLMEarChart, path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "wavlm_ear_chart_5class_v1",
        "platonic_map": {
            "mu_a": chart.platonic_map.mu_a.detach().cpu(),
            "mu_b": chart.platonic_map.mu_b.detach().cpu(),
            "operator": chart.platonic_map.operator.detach().cpu(),
            "alpha": float(chart.platonic_map.alpha),
            "gamma": float(chart.platonic_map.gamma),
            "scale": float(chart.platonic_map.scale),
            "rank": chart.platonic_map.rank,
        },
        "basis_b": chart.basis_b.detach().cpu(),
        "enc_proj": chart.enc_proj.detach().cpu(),
        "packet_rank": int(chart.packet_rank),
        "feat_mean": chart.feat_mean.detach().cpu(),
        "feat_std": chart.feat_std.detach().cpu(),
        "emotion_centroids": {k: v.detach().cpu() for k, v in chart.emotion_centroids.items()},
        "feature_emotion_offsets": {k: v.detach().cpu() for k, v in chart.feature_emotion_offsets.items()},
        "probe_coef": chart.probe_coef.detach().cpu(),
        "probe_intercept": chart.probe_intercept.detach().cpu(),
        "selected_layers": tuple(int(l) for l in chart.selected_layers),
        "affect_labels": tuple(chart.affect_labels),
        "model_id": str(chart.model_id),
        "feat_dim": int(chart.feat_dim),
        "target_dim": int(chart.target_dim),
        "neutral_min_prob": float(chart.neutral_min_prob),
        "expressive_min_margin": float(chart.expressive_min_margin),
        "temperature": float(chart.temperature),
        "wire_bytes": int(chart.wire_bytes),
    }
    torch.save(payload, out_path)
    return out_path


def load_wavlm_ear_chart(path: str | Path) -> WavLMEarChart:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    pm = payload["platonic_map"]
    return WavLMEarChart(
        platonic_map=WhitenedPlatonicMap(
            mu_a=pm["mu_a"].detach().cpu(),
            mu_b=pm["mu_b"].detach().cpu(),
            operator=pm["operator"].detach().cpu(),
            alpha=float(pm["alpha"]),
            gamma=float(pm["gamma"]),
            scale=float(pm["scale"]),
            rank=None if pm.get("rank") is None else int(pm["rank"]),
        ),
        basis_b=payload["basis_b"].detach().cpu(),
        enc_proj=payload["enc_proj"].detach().cpu(),
        packet_rank=int(payload["packet_rank"]),
        feat_mean=payload["feat_mean"].detach().cpu(),
        feat_std=payload["feat_std"].detach().cpu(),
        emotion_centroids={k: v.detach().cpu() for k, v in payload["emotion_centroids"].items()},
        feature_emotion_offsets={k: v.detach().cpu() for k, v in payload["feature_emotion_offsets"].items()},
        probe_coef=payload["probe_coef"].detach().cpu(),
        probe_intercept=payload["probe_intercept"].detach().cpu(),
        selected_layers=tuple(int(l) for l in payload["selected_layers"]),
        affect_labels=tuple(payload["affect_labels"]),
        model_id=str(payload["model_id"]),
        feat_dim=int(payload["feat_dim"]),
        target_dim=int(payload["target_dim"]),
        neutral_min_prob=float(payload.get("neutral_min_prob", 0.28)),
        expressive_min_margin=float(payload.get("expressive_min_margin", 0.14)),
        temperature=float(payload.get("temperature", 0.18)),
        wire_bytes=int(payload.get("wire_bytes", PLATONIC_KEY_BYTES)),
    )


def _load_real_brain_5class_prototypes(
    tap_path: Path = DEFAULT_TAP_PATH,
    proj_path: Path = DEFAULT_PROJ_PATH,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Load real Qwen4-35B-A3B Layer-24 256-D class centroids across 5 classes."""
    if tap_path.is_file() and proj_path.is_file():
        from arcuate.platonic.strata_35b_calibrator import (
            CALIBRATION_PROMPTS_35B,
            DEFAULT_EOS_TOKEN_IDS,
            extract_layer_states_from_tap,
            read_strata_tap_file,
            simulate_strata_bf16_proj_cpu,
        )

        td = read_strata_tap_file(tap_path)
        if 24 in td.tap_layers:
            layer_states = extract_layer_states_from_tap(td, eos_ids=DEFAULT_EOS_TOKEN_IDS)
            proj_u16 = np.fromfile(str(proj_path), dtype="<u2").reshape(td.n_embd, PLATONIC_KEY_DIM)
            coords = simulate_strata_bf16_proj_cpu(layer_states[24], proj_u16)
            prompts = list(CALIBRATION_PROMPTS_35B)
            if len(prompts) == coords.shape[0]:
                by_aff: dict[str, list[np.ndarray]] = defaultdict(list)
                for i, p in enumerate(prompts):
                    by_aff[str(p["affect"])].append(coords[i])
                return {
                    "neutral": np.mean(by_aff["calm"], axis=0).astype(np.float32),
                    "warm": np.mean(by_aff["warm"], axis=0).astype(np.float32),
                    "excited": np.mean(by_aff["excited"], axis=0).astype(np.float32),
                    "urgent": np.mean(by_aff["urgent"], axis=0).astype(np.float32),
                    "sad": np.mean(by_aff["sad"], axis=0).astype(np.float32),
                }

    rng = np.random.default_rng(seed + 515)
    q_proto, _ = np.linalg.qr(rng.standard_normal((PLATONIC_KEY_DIM, len(WAVLM_AFFECT_LABELS))))
    return {lbl: (q_proto[:, i] * 4.0).astype(np.float32) for i, lbl in enumerate(WAVLM_AFFECT_LABELS)}


def _load_ravdess_5class_records() -> list[dict[str, Any]]:
    """Load real human RAVDESS records filtered to the 5 target affect classes."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    parquet_path = hf_hub_download(
        "AbstractTTS/RAVDESS",
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(parquet_path, columns=["file", "audio", "gender", "emotion", "intensity"])
    records: list[dict[str, Any]] = []
    for row in table.to_pylist():
        raw_emo = str(row["emotion"]).strip().lower()
        mapped = RAVDESS_TO_5CLASS.get(raw_emo)
        if mapped is None:
            continue
        file_name = str(row["file"])
        actor = file_name.split("-")[0]
        audio_info = row["audio"]
        raw_bytes = audio_info.get("bytes")
        pcm, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        pcm_16k = _resample_audio(pcm, int(sr), WAVLM_SAMPLE_RATE)
        records.append(
            {
                "file": file_name,
                "actor": actor,
                "gender": str(row["gender"]),
                "raw_emotion": raw_emo,
                "affect": mapped,
                "intensity": str(row.get("intensity", "normal")),
                "pcm_16k": pcm_16k,
            }
        )
    return records


def _extract_wavlm_layer_bank(
    records: Sequence[dict[str, Any]],
    *,
    mock: bool = False,
    seed: int = 42,
) -> tuple[dict[int, np.ndarray], np.ndarray, list[float]]:
    """Extract per-candidate-layer ``[N, 1536]`` WavLM features + ``[N, 12]`` prosody."""
    n = len(records)
    layer_feats: dict[int, np.ndarray] = {
        layer_idx: np.zeros((n, WAVLM_HIDDEN_DIM * 2), dtype=np.float32)
        for layer_idx in CANDIDATE_WAVLM_LAYERS
    }
    prosody_feats = np.zeros((n, PROSODY_FEAT_DIM), dtype=np.float32)
    extract_ms: list[float] = []

    if mock:
        rng = np.random.default_rng(seed + 88)
        actors = sorted({str(r["actor"]) for r in records})
        spk_bias = {a: rng.normal(0.0, 0.35, size=(WAVLM_HIDDEN_DIM * 2,)).astype(np.float32) for a in actors}
        q_emo, _ = np.linalg.qr(rng.standard_normal((WAVLM_HIDDEN_DIM * 2, len(WAVLM_AFFECT_LABELS))))
        for layer_idx in CANDIDATE_WAVLM_LAYERS:
            gain = 2.6 if layer_idx in (6, 9, 12) else 0.9
            noise_s = 0.09 if layer_idx in (6, 9, 12) else 0.28
            for i, rec in enumerate(records):
                emo_i = WAVLM_AFFECT_LABELS.index(str(rec["affect"]))
                vec = (
                    gain * q_emo[:, emo_i]
                    + spk_bias[str(rec["actor"])]
                    + rng.normal(0.0, noise_s, size=(WAVLM_HIDDEN_DIM * 2,)).astype(np.float32)
                )
                layer_feats[layer_idx][i] = vec
        for i, rec in enumerate(records):
            t0 = time.perf_counter()
            _, desc = _fast_numpy_prosody_and_spectrum(rec["pcm_16k"], sr=WAVLM_SAMPLE_RATE)
            prosody_feats[i] = desc
            extract_ms.append((time.perf_counter() - t0) * 1000.0)
        return layer_feats, prosody_feats, extract_ms

    from transformers import AutoFeatureExtractor, WavLMModel

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    extractor = AutoFeatureExtractor.from_pretrained(WAVLM_MODEL_ID)
    model = WavLMModel.from_pretrained(WAVLM_MODEL_ID, output_hidden_states=True).to(device).eval()

    try:
        with torch.inference_mode():
            for i, rec in enumerate(records):
                pcm = np.asarray(rec["pcm_16k"], dtype=np.float32)
                if pcm.size < 320:
                    pcm = np.pad(pcm, (0, 320 - pcm.size))
                t0 = time.perf_counter()
                inputs = extractor(pcm, sampling_rate=WAVLM_SAMPLE_RATE, return_tensors="pt")
                input_values = inputs["input_values"].to(device)
                outputs = model(input_values, output_hidden_states=True)
                hidden_states = outputs.hidden_states  # tuple len 13 ([1, T, 768])

                # Energy-based non-silent frame mask at WavLM ~50 Hz stride (320 samples/frame).
                n_frames = int(hidden_states[-1].shape[1])
                hop = max(1, len(pcm) // max(1, n_frames))
                frame_rms = np.asarray(
                    [
                        float(np.sqrt(np.mean(pcm[f * hop : min(len(pcm), (f + 1) * hop + 160)] ** 2) + 1e-12))
                        for f in range(n_frames)
                    ],
                    dtype=np.float32,
                )
                thr = max(0.08 * float(np.max(frame_rms)), 1e-4)
                active_mask = torch.from_numpy(frame_rms >= thr).to(device)
                if not bool(active_mask.any()):
                    active_mask = torch.ones(n_frames, dtype=torch.bool, device=device)

                for layer_idx in CANDIDATE_WAVLM_LAYERS:
                    h = hidden_states[layer_idx][0, :n_frames, :].float()[active_mask]
                    mu = h.mean(dim=0)
                    sd = h.std(dim=0, unbiased=False) if h.shape[0] > 1 else torch.zeros_like(mu)
                    layer_feats[layer_idx][i] = torch.cat([mu, sd], dim=0).cpu().numpy()

                _, desc = _fast_numpy_prosody_and_spectrum(pcm, sr=WAVLM_SAMPLE_RATE)
                prosody_feats[i] = desc
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                extract_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return layer_feats, prosody_feats, extract_ms


def _combine_layers_and_prosody(
    layer_feats: dict[int, np.ndarray],
    prosody_feats: np.ndarray,
    layers: Sequence[int],
) -> np.ndarray:
    stacked = np.stack([layer_feats[int(l)] for l in layers], axis=0).mean(axis=0)
    return np.concatenate([stacked, prosody_feats], axis=1).astype(np.float32)


def _select_layers_actor_cv(
    layer_feats: dict[int, np.ndarray],
    prosody_feats: np.ndarray,
    emotions: Sequence[str],
    actors: Sequence[str],
    train_indices: Sequence[int],
    targets: np.ndarray,
) -> tuple[tuple[int, ...], dict[str, dict[str, float]]]:
    """Select WavLM layer combination via actor-grouped CV strictly inside training actors."""
    train_actors = sorted({actors[i] for i in train_indices})
    # Group 18 training actors into 6 groups of 3 actors each.
    actor_to_group = {a: idx // 3 for idx, a in enumerate(train_actors)}
    n_groups = max(2, len(set(actor_to_group.values())))

    layer_scores: dict[str, dict[str, float]] = {}
    best_combo: tuple[int, ...] = (6, 9, 12)
    best_tuple = (-1.0, -1.0)

    for combo in CANDIDATE_LAYER_SETS:
        feats = _combine_layers_and_prosody(layer_feats, prosody_feats, combo)
        accs: list[float] = []
        f1s: list[float] = []
        for grp in range(n_groups):
            tr = [i for i in train_indices if actor_to_group[actors[i]] != grp]
            va = [i for i in train_indices if actor_to_group[actors[i]] == grp]
            if not tr or not va:
                continue
            chart = WavLMEarChart.fit(
                feats[tr],
                targets[tr],
                [emotions[i] for i in tr],
                selected_layers=combo,
            )
            preds = []
            trues = [emotions[i] for i in va]
            for i in va:
                pkt, crc = chart.encode_packet_bytes(feats[i])
                pred, _, _ = chart.decode_affect_from_packet_bytes(pkt, expected_crc32=crc)
                preds.append(pred)
            accs.append(float(np.mean([p == t for p, t in zip(preds, trues)])))
            f1s.append(float(f1_score(trues, preds, labels=list(WAVLM_AFFECT_LABELS), average="macro", zero_division=0)))

        mean_acc = float(np.mean(accs)) if accs else 0.0
        mean_f1 = float(np.mean(f1s)) if f1s else 0.0
        key = "+".join(str(x) for x in combo)
        layer_scores[key] = {"actor_cv_top1": mean_acc, "actor_cv_macro_f1": mean_f1}
        score_key = (mean_f1, mean_acc)
        if score_key > best_tuple:
            best_tuple = score_key
            best_combo = combo

    return best_combo, layer_scores


def _evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> dict[str, Any]:
    labels = list(WAVLM_AFFECT_LABELS)
    acc = float(np.mean([t == p for t, p in zip(y_true, y_pred)])) if y_true else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    neutral_idx = [i for i, t in enumerate(y_true) if t == "neutral"]
    neutral_spec = (
        float(np.mean([y_pred[i] == "neutral" for i in neutral_idx])) if neutral_idx else 0.0
    )
    neutral_false_sad = (
        float(np.mean([y_pred[i] == "sad" for i in neutral_idx])) if neutral_idx else 0.0
    )

    per_class = {
        lbl: {
            "precision": float(rep[lbl]["precision"]),
            "recall": float(rep[lbl]["recall"]),
            "f1": float(rep[lbl]["f1-score"]),
            "support": int(rep[lbl]["support"]),
        }
        for lbl in labels
    }
    return {
        "n_samples": len(y_true),
        "top1_accuracy": acc,
        "macro_f1": macro_f1,
        "neutral_recall_specificity": neutral_spec,
        "neutral_false_sad_rate": neutral_false_sad,
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def run_wavlm_ear_bridge(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    mock: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate the 5-class real-human WavLM Ear-to-Brain chart."""
    if not mock:
        from arcuate.platonic.brain_to_tts_bridge import _pin_gpu1_env

        _pin_gpu1_env()

    t0 = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if mock:
        rng = np.random.default_rng(seed + 19)
        records: list[dict[str, Any]] = []
        actors = list(RAVDESS_TRAIN_ACTORS[:6]) + list(RAVDESS_TEST_ACTORS[:4])
        for actor in actors:
            for aff in WAVLM_AFFECT_LABELS:
                reps = 2 if aff == "neutral" else 4
                for r in range(reps):
                    t_arr = np.arange(int(1.2 * WAVLM_SAMPLE_RATE), dtype=np.float32) / float(WAVLM_SAMPLE_RATE)
                    base_f0 = 130.0 if int(actor[-2:]) % 2 == 1 else 210.0
                    p_off, e_off = _MOCK_WAVLM_OFFSETS[aff]
                    f0 = base_f0 * (1.0 + 0.14 * p_off)
                    wav = (0.12 + 0.05 * e_off) * np.sin(2.0 * np.pi * f0 * t_arr)
                    wav += rng.normal(0.0, 0.002, size=wav.size).astype(np.float32)
                    records.append(
                        {
                            "file": f"{actor}-{aff}-{r}.wav",
                            "actor": actor,
                            "gender": "male" if int(actor[-2:]) % 2 == 1 else "female",
                            "raw_emotion": aff,
                            "affect": aff,
                            "intensity": "normal",
                            "pcm_16k": wav,
                        }
                    )
    else:
        records = _load_ravdess_5class_records()

    actors = [str(r["actor"]) for r in records]
    emotions = [str(r["affect"]) for r in records]
    train_indices = [i for i, a in enumerate(actors) if a in set(RAVDESS_TRAIN_ACTORS)]
    test_indices = [i for i, a in enumerate(actors) if a in set(RAVDESS_TEST_ACTORS)]
    if set(actors[i] for i in train_indices) & set(actors[i] for i in test_indices):
        raise RuntimeError("Speaker leakage between train and test actors!")

    brain_protos = _load_real_brain_5class_prototypes(seed=seed)
    targets = np.stack([brain_protos[e] for e in emotions], axis=0).astype(np.float32)

    layer_feats, prosody_feats, extract_ms = _extract_wavlm_layer_bank(records, mock=mock, seed=seed)

    # Layer selection strictly via actor-grouped CV on training actors.
    best_layers, layer_cv = _select_layers_actor_cv(
        layer_feats, prosody_feats, emotions, actors, train_indices, targets
    )
    feats_all = _combine_layers_and_prosody(layer_feats, prosody_feats, best_layers)

    # Fit primary 5-class WavLM Ear chart strictly on training actors.
    chart = WavLMEarChart.fit(
        feats_all[train_indices],
        targets[train_indices],
        [emotions[i] for i in train_indices],
        selected_layers=best_layers,
    )

    # Evaluate zero-shot on completely unseen test actors + packet latency + CRC32.
    y_true_zs: list[str] = []
    y_pred_zs: list[str] = []
    y_pred_centroid: list[str] = []
    y_pred_shuf: list[str] = []
    proj_ms: list[float] = []
    crc_ok = 0

    rng_eval = np.random.default_rng(seed + 404)
    shuf_perm = rng_eval.permutation(len(test_indices)).tolist()
    shuffled_targets = targets[train_indices][rng_eval.permutation(len(train_indices))]
    shuffled_chart = WavLMEarChart.fit(
        feats_all[train_indices],
        shuffled_targets,
        [emotions[train_indices[k]] for k in rng_eval.permutation(len(train_indices))],
        selected_layers=best_layers,
    )

    for rel_i, idx in enumerate(test_indices):
        t_p0 = time.perf_counter()
        pkt, crc = chart.encode_packet_bytes(feats_all[idx])
        pred_probe, _, _ = chart.decode_affect_from_packet_bytes(pkt, expected_crc32=crc, mode="probe")
        proj_ms.append((time.perf_counter() - t_p0) * 1000.0)
        crc_ok += int(len(pkt) == PLATONIC_KEY_BYTES and (zlib.crc32(pkt) & 0xFFFFFFFF) == crc)
        pred_cent, _, _ = chart.decode_affect_from_packet_bytes(pkt, expected_crc32=crc, mode="centroid")

        shuf_idx = test_indices[shuf_perm[rel_i]]
        spkt, scrc = shuffled_chart.encode_packet_bytes(feats_all[shuf_idx])
        pred_s, _, _ = shuffled_chart.decode_affect_from_packet_bytes(spkt, expected_crc32=scrc, mode="probe")

        y_true_zs.append(emotions[idx])
        y_pred_zs.append(pred_probe)
        y_pred_centroid.append(pred_cent)
        y_pred_shuf.append(pred_s)

    zero_shot_metrics = _evaluate_predictions(y_true_zs, y_pred_zs)
    centroid_metrics = _evaluate_predictions(y_true_zs, y_pred_centroid)
    shuffled_metrics = _evaluate_predictions(y_true_zs, y_pred_shuf)

    # 3-shot Personal Speaker Calibration on each unseen test actor:
    # hold out 1 neutral + 1 excited + 1 urgent/sad from that actor, test on remaining utterances.
    y_true_pers: list[str] = []
    y_pred_pers: list[str] = []
    pers_fit_ms: list[float] = []
    test_actors = sorted({actors[i] for i in test_indices})
    for actor in test_actors:
        actor_idxs = [i for i in test_indices if actors[i] == actor]
        calib_idxs: list[int] = []
        for target_aff in ("neutral", "excited", "sad", "urgent"):
            if len(calib_idxs) >= 3:
                break
            cands = [i for i in actor_idxs if emotions[i] == target_aff and i not in calib_idxs]
            if cands:
                calib_idxs.append(cands[0])
        eval_idxs = [i for i in actor_idxs if i not in set(calib_idxs)]
        calibrator = chart.make_calibrator()
        cal_info = calibrator.fit_calibration(
            feats_all[calib_idxs],
            [emotions[i] for i in calib_idxs],
        )
        pers_fit_ms.append(float(cal_info["fit_ms"]))
        for idx in eval_idxs:
            adapted = calibrator.transform(feats_all[idx])
            pkt, crc = chart.encode_packet_bytes(adapted)
            pred_p, _, _ = chart.decode_affect_from_packet_bytes(pkt, expected_crc32=crc, mode="probe")
            y_true_pers.append(emotions[idx])
            y_pred_pers.append(pred_p)

    personal_metrics = _evaluate_predictions(y_true_pers, y_pred_pers)

    chart_path = save_wavlm_ear_chart(chart, out_root / "wavlm_ear_chart_5class.pt")
    metrics_payload = {
        "sprint": 14,
        "track": "wavlm_ear_to_brain_5class",
        "mock": bool(mock),
        "seed": int(seed),
        "model_id": WAVLM_MODEL_ID,
        "affect_labels": list(WAVLM_AFFECT_LABELS),
        "selected_layers": list(best_layers),
        "layer_cv": layer_cv,
        "n_train_actors": len(set(actors[i] for i in train_indices)),
        "n_test_actors": len(test_actors),
        "train_actors": sorted({actors[i] for i in train_indices}),
        "test_actors": test_actors,
        "n_train_utterances": len(train_indices),
        "n_test_utterances": len(test_indices),
        "wire_packet_bytes": int(PLATONIC_KEY_BYTES),
        "crc32_pass_rate": float(crc_ok / max(1, len(test_indices))),
        "mean_extract_ms": float(np.mean(extract_ms)) if extract_ms else 0.0,
        "mean_project_ms": float(np.mean(proj_ms)) if proj_ms else 0.0,
        "mean_total_ear_ms": float(np.mean(extract_ms) + np.mean(proj_ms)) if extract_ms and proj_ms else 0.0,
        "mean_personal_fit_ms": float(np.mean(pers_fit_ms)) if pers_fit_ms else 0.0,
        "zero_shot": zero_shot_metrics,
        "zero_shot_centroid_head": {
            "top1_accuracy": centroid_metrics["top1_accuracy"],
            "macro_f1": centroid_metrics["macro_f1"],
        },
        "personal_3shot": personal_metrics,
        "shuffled_control": {
            "top1_accuracy": shuffled_metrics["top1_accuracy"],
            "macro_f1": shuffled_metrics["macro_f1"],
        },
        "elapsed_s": float(time.perf_counter() - t0),
        "chart_path": str(chart_path),
    }
    (out_root / "wavlm_ear_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sprint 14 5-Class Real-Human WavLM Ear-to-Brain Bridge.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args(argv)


class WavLMFeatureExtractor:
    """Persistent GPU/CPU single-utterance ``microsoft/wavlm-base-plus`` + prosody extractor."""

    def __init__(
        self,
        *,
        selected_layers: Sequence[int] = (6, 9, 12),
        device: str = "cuda:0",
        model_id: str = WAVLM_MODEL_ID,
    ) -> None:
        self.selected_layers = tuple(int(l) for l in selected_layers)
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.model_id = model_id
        self._extractor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._extractor is not None:
            return
        from transformers import AutoFeatureExtractor, WavLMModel

        self._extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
        self._model = WavLMModel.from_pretrained(
            self.model_id,
            output_hidden_states=True,
        ).to(self.device).eval()

    def extract_features(self, pcm: np.ndarray, sr: int = WAVLM_SAMPLE_RATE) -> np.ndarray:
        """Extract single-utterance ``[1548]`` float32 vector matching ``WavLMEarChart``."""
        self._ensure_loaded()
        wav = _resample_audio(np.asarray(pcm, dtype=np.float32).reshape(-1), int(sr), WAVLM_SAMPLE_RATE)
        if wav.size < 320:
            wav = np.pad(wav, (0, 320 - wav.size))
        with torch.inference_mode():
            inputs = self._extractor(wav, sampling_rate=WAVLM_SAMPLE_RATE, return_tensors="pt")
            input_values = inputs["input_values"].to(self.device)
            outputs = self._model(input_values, output_hidden_states=True)
            hidden_states = outputs.hidden_states

            n_frames = int(hidden_states[-1].shape[1])
            hop = max(1, len(wav) // max(1, n_frames))
            frame_rms = np.asarray(
                [
                    float(np.sqrt(np.mean(wav[f * hop : min(len(wav), (f + 1) * hop + 160)] ** 2) + 1e-12))
                    for f in range(n_frames)
                ],
                dtype=np.float32,
            )
            thr = max(0.08 * float(np.max(frame_rms)), 1e-4)
            active_mask = torch.from_numpy(frame_rms >= thr).to(self.device)
            if not bool(active_mask.any()):
                active_mask = torch.ones(n_frames, dtype=torch.bool, device=self.device)

            layer_vecs: list[np.ndarray] = []
            for layer_idx in self.selected_layers:
                h = hidden_states[layer_idx][0, :n_frames, :].float()[active_mask]
                mu = h.mean(dim=0)
                sd = h.std(dim=0, unbiased=False) if h.shape[0] > 1 else torch.zeros_like(mu)
                layer_vecs.append(torch.cat([mu, sd], dim=0).cpu().numpy())

        stacked = np.mean(np.stack(layer_vecs, axis=0), axis=0)
        _, desc = _fast_numpy_prosody_and_spectrum(wav, sr=WAVLM_SAMPLE_RATE)
        return np.ascontiguousarray(np.concatenate([stacked, desc], axis=0), dtype=np.float32)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    res = run_wavlm_ear_bridge(out_dir=args.out_dir, mock=args.mock, seed=args.seed)
    print(
        json.dumps(
            {
                "selected_layers": res["selected_layers"],
                "n_train_utterances": res["n_train_utterances"],
                "n_test_utterances": res["n_test_utterances"],
                "mean_total_ear_ms": res["mean_total_ear_ms"],
                "zero_shot_top1": res["zero_shot"]["top1_accuracy"],
                "zero_shot_macro_f1": res["zero_shot"]["macro_f1"],
                "neutral_specificity": res["zero_shot"]["neutral_recall_specificity"],
                "neutral_false_sad": res["zero_shot"]["neutral_false_sad_rate"],
                "personal_3shot_top1": res["personal_3shot"]["top1_accuracy"],
                "personal_3shot_macro_f1": res["personal_3shot"]["macro_f1"],
                "shuffled_top1": res["shuffled_control"]["top1_accuracy"],
            },
            indent=2,
        )
    )
    return 0


__all__ = [
    "CANDIDATE_WAVLM_LAYERS",
    "RAVDESS_TO_5CLASS",
    "WAVLM_AFFECT_LABELS",
    "WAVLM_MODEL_ID",
    "WavLMEarChart",
    "WavLMFeatureExtractor",
    "load_wavlm_ear_chart",
    "main",
    "run_wavlm_ear_bridge",
    "save_wavlm_ear_chart",
]

if __name__ == "__main__":
    sys.exit(main())
