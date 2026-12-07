"""Sequential GPU-1 Sprint-1 Benchmark Shootout (Beta vs. Alpha + Live Strata :8010 E2E)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arcuate.bench.if_bench import IFBenchCase, build_if_bench_dataset
from arcuate.bench.metrics import score_acoustics, score_barge_in, score_entity_fidelity
from arcuate.gpu_guard import snapshot_resources
from arcuate.shm_bus import DialogueState, ShmAvatarBus, SpanIPCChannel
from arcuate.strata_client import OralClauseEvent, PrefaceEvent, StatsEvent, StrataClient

DEFAULT_OUT_DIR = _REPO_ROOT / "results" / "sprint1"
DEFAULT_REPORT_PATH = _REPO_ROOT / "results" / "SPRINT1_REPORT.md"
IPC_ENDPOINT = "ipc:///dev/shm/arcuate_spans.sock"
TARGET_SAMPLE_RATE = 24000
FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz

E2E_TURNS: tuple[dict[str, Any], ...] = (
    {
        "turn_id": "e2e_fast_01",
        "thinking": False,
        "max_tokens": 160,
        "prompt": "Give me a quick two-sentence tip for packing for Seattle in November.",
    },
    {
        "turn_id": "e2e_fast_02",
        "thinking": False,
        "max_tokens": 160,
        "prompt": "Confirm gate B-14 boards at 7:45 AM and remind me to bring photo ID in two short sentences.",
    },
    {
        "turn_id": "e2e_fast_03",
        "thinking": False,
        "max_tokens": 160,
        "prompt": "Explain in two short sentences why sound travels faster in water than in air.",
    },
    {
        "turn_id": "e2e_think_01",
        "thinking": True,
        "max_tokens": 220,
        "prompt": "If a meeting starts at 2:15 PM and lasts 95 minutes, what time does it end? Answer in two concise sentences.",
    },
    {
        "turn_id": "e2e_think_02",
        "thinking": True,
        "max_tokens": 220,
        "prompt": "Compare 15 percent of 240 against 12 percent of 320 and state which is larger in two concise sentences.",
    },
)


def _pin_gpu1_env() -> None:
    """Pin GPU-1 isolation and CPU thread env vars prior to importing torch."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ.setdefault("NO_TORCH_COMPILE", "1")


def _build_child_env() -> dict[str, str]:
    """Return environment dictionary enforcing GPU-1 isolation for child processes."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["NO_TORCH_COMPILE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile on an already-sorted non-empty list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_series(values: Sequence[float]) -> dict[str, float]:
    """Return count, mean, p50, p95, p99, min, and max for a numeric sequence."""
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(clean),
        "mean": round(float(statistics.mean(clean)), 3),
        "p50": round(_percentile(clean, 50.0), 3),
        "p95": round(_percentile(clean, 95.0), 3),
        "p99": round(_percentile(clean, 99.0), 3),
        "min": round(clean[0], 3),
        "max": round(clean[-1], 3),
    }


def _load_manifest(dataset_dir: Path) -> list[IFBenchCase]:
    """Load IF-Bench manifest JSON back into `IFBenchCase` dataclasses."""
    raw = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    return [IFBenchCase(**item) for item in raw]


def _push_pcm_to_bus(
    audio_24k: Any,
    bus: ShmAvatarBus | None,
    dialogue_state: DialogueState = DialogueState.SPEAKING_GROUNDED_ANSWER,
) -> list[float]:
    """Slice 24 kHz mono float32 audio into 80 ms frames and push to `ShmAvatarBus`."""
    import numpy as np

    latencies: list[float] = []
    if audio_24k is None or len(audio_24k) == 0:
        return latencies
    arr = np.ascontiguousarray(audio_24k, dtype=np.float32).reshape(-1)
    for start in range(0, arr.size, FRAME_SAMPLES):
        t0 = time.perf_counter()
        chunk = arr[start : start + FRAME_SAMPLES]
        if chunk.size < FRAME_SAMPLES:
            padded = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            padded[: chunk.size] = chunk
            chunk = padded
        if bus is not None:
            bus.push_frame(chunk, dialogue_state)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


def _run_backend_stage(backend_key: str, out_dir: Path) -> None:
    """Child-process worker for Stage 1 (Beta) or Stage 2 (Alpha)."""
    _pin_gpu1_env()
    import torch

    from arcuate.backends.alpha_duetaspan import AlphaDuetaSpanBackend
    from arcuate.backends.beta_expressive import BetaExpressiveBackend

    dataset_dir = out_dir / "dataset"
    cases = _load_manifest(dataset_dir)
    audio_dir = out_dir / "audio" / backend_key
    audio_dir.mkdir(parents=True, exist_ok=True)

    snap_start = snapshot_resources()
    t_load0 = time.perf_counter()
    if backend_key == "beta":
        backend = BetaExpressiveBackend()
    elif backend_key == "alpha":
        backend = AlphaDuetaSpanBackend()
    else:
        raise ValueError(f"Unknown backend_key: {backend_key!r}")

    backend.load()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    snap_loaded = snapshot_resources()
    torch_alloc_mib = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)

    bus = ShmAvatarBus(name=f"arcuate_sprint1_{backend_key}", capacity_frames=512, create=True)
    results: list[dict[str, Any]] = []
    try:
        for idx, case in enumerate(cases, start=1):
            out_wav = audio_dir / f"{case.case_id}.wav"
            res = backend.synthesize_span_turn(
                case_id=case.case_id,
                user_prompt_wav=case.user_wav_path,
                brain_oral_text=case.brain_oral_text,
                tone=case.tone,
                rate=case.rate,
                out_wav_path=out_wav,
                shm_bus=bus,
                barge_in_at_s=case.barge_in_at_s,
                barge_in_wav=case.barge_in_wav_path,
            )
            row = asdict(res)
            row["category"] = case.category
            row["tone"] = case.tone
            row["rate"] = case.rate
            results.append(row)
            print(
                f"[{backend_key}] {idx:02d}/{len(cases)} {case.case_id}: "
                f"dur={res.duration_s:.2f}s ttfa={res.ttfa_ms:.1f}ms "
                f"rtf={res.rtf:.3f} vram={res.peak_gpu1_vram_mib:.1f}MiB",
                flush=True,
            )
    finally:
        bus.close(unlink=True)
        backend.close()

    snap_end = snapshot_resources()
    payload = {
        "backend_key": backend_key,
        "backend_name": backend.name,
        "load_ms": round(load_ms, 2),
        "load_gpu1_vram_mib": snap_loaded["gpu1_used_mib"],
        "load_torch_alloc_mib": round(torch_alloc_mib, 2),
        "snap_start": snap_start,
        "snap_loaded": snap_loaded,
        "snap_end": snap_end,
        "cases": results,
    }
    raw_path = out_dir / f"{backend_key}_raw.json"
    raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_scorer_stage(out_dir: Path) -> None:
    """Child-process worker for Stage 3: WhisperEvaluator + metrics.py on Alpha & Beta WAVs."""
    _pin_gpu1_env()
    from arcuate.turn_ears import WhisperEvaluator

    cases = _load_manifest(out_dir / "dataset")
    case_map = {c.case_id: c for c in cases}

    beta_raw = json.loads((out_dir / "beta_raw.json").read_text(encoding="utf-8"))
    alpha_raw = json.loads((out_dir / "alpha_raw.json").read_text(encoding="utf-8"))

    snap_start = snapshot_resources()
    t_load0 = time.perf_counter()
    evaluator = WhisperEvaluator()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    snap_loaded = snapshot_resources()

    scored: dict[str, list[dict[str, Any]]] = {"beta": [], "alpha": []}
    try:
        for backend_key, raw_doc in (("beta", beta_raw), ("alpha", alpha_raw)):
            for row in raw_doc["cases"]:
                case = case_map[row["case_id"]]
                wav_path = row["wav_path"]
                asr = evaluator.transcribe(wav_path, language="en")
                asr_text = asr["text"]

                fidelity = score_entity_fidelity(asr_text, case.target_entities)
                boundary_sec = (
                    float(row["duration_s"]) * 0.5
                    if float(row.get("duration_s", 0.0)) >= 0.4
                    else None
                )
                acoustics = score_acoustics(wav_path, boundary_sec=boundary_sec)
                barge = (
                    score_barge_in(
                        wav_path,
                        barge_in_at_s=case.barge_in_at_s,
                        stop_latency_ms=row.get("barge_in_stop_latency_ms"),
                    )
                    if case.barge_in_at_s is not None
                    else None
                )
                scored[backend_key].append(
                    {
                        "case_id": case.case_id,
                        "category": case.category,
                        "tone": case.tone,
                        "rate": case.rate,
                        "brain_oral_text": case.brain_oral_text,
                        "target_entities": case.target_entities,
                        "spoken_ledger_text": row.get("spoken_ledger_text", ""),
                        "asr_text": asr_text,
                        "fidelity": fidelity,
                        "acoustics": acoustics,
                        "barge_in": barge,
                    }
                )
                print(
                    f"[score:{backend_key}] {case.case_id}: "
                    f"wer={fidelity['entity_wer']:.3f} em={fidelity['span_em']:.0f} "
                    f"recall={fidelity['entity_recall']:.2f} f0={acoustics['f0_mean_hz']:.1f}Hz",
                    flush=True,
                )
    finally:
        evaluator.close()

    snap_end = snapshot_resources()
    out_doc = {
        "whisper_model": evaluator.model_name,
        "load_ms": round(load_ms, 2),
        "snap_start": snap_start,
        "snap_loaded": snap_loaded,
        "snap_end": snap_end,
        "scored": scored,
    }
    (out_dir / "scorer_raw.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")


def _run_strata_producer(
    turn: dict[str, Any],
    client: StrataClient,
    ipc_tx: SpanIPCChannel,
    turn_t0_ns: int,
    err_q: queue.Queue[BaseException],
) -> None:
    """Stream one Strata turn and forward protocol directives over ZeroMQ IPC."""
    try:
        stats: StatsEvent | None = None
        preface_ms: float | None = None
        for event in client.stream_turn(
            user_text=turn["prompt"],
            thinking=bool(turn["thinking"]),
            max_tokens=int(turn["max_tokens"]),
        ):
            if isinstance(event, PrefaceEvent):
                preface_ms = float(event.elapsed_ms)
                ipc_tx.send_directive(
                    kind="preface",
                    text=event.text,
                    tone="curious",
                    rate="normal",
                    extra={"elapsed_ms": event.elapsed_ms, "turn_t0_ns": turn_t0_ns},
                )
            elif isinstance(event, OralClauseEvent):
                ipc_tx.send_directive(
                    kind="oral",
                    text=event.text,
                    tone=event.tone,
                    rate=event.rate,
                    extra={
                        "clause_idx": event.clause_idx,
                        "elapsed_ms": event.elapsed_ms,
                        "turn_t0_ns": turn_t0_ns,
                    },
                )
            elif isinstance(event, StatsEvent):
                stats = event

        ipc_tx.send_directive(
            kind="end",
            text="",
            extra={
                "ttft_ms": stats.ttft_ms if stats else 0.0,
                "preface_ms": preface_ms,
                "first_oral_clause_ms": stats.first_oral_clause_ms if stats else 0.0,
                "total_ms": stats.total_ms if stats else 0.0,
                "completion_tokens": stats.completion_tokens if stats else 0,
                "tok_per_s": stats.tok_per_s if stats else 0.0,
            },
        )
    except BaseException as exc:  # pragma: no cover - surfaced to consumer thread
        err_q.put(exc)
        try:
            ipc_tx.send_directive(kind="error", text=str(exc))
        except Exception:
            pass


def _run_e2e_turn_beta(
    backend: Any,
    turn: dict[str, Any],
    ipc_rx: SpanIPCChannel,
    bus: ShmAvatarBus,
    turn_t0_ns: int,
    out_wav: Path,
) -> dict[str, Any]:
    """Consume IPC clauses with `BetaExpressiveBackend` and push 80 ms frames."""
    import numpy as np
    import soundfile as sf
    import torch

    from arcuate.backends.beta_expressive import _concat_with_crossfade, map_tone_rate_to_instruct

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(0)

    backend.reset()
    clause_wavs: list[np.ndarray] = []
    clauses_meta: list[dict[str, Any]] = []
    frame_latencies_ms: list[float] = []
    voice_ttfa_ms: float | None = None
    total_brain_to_voice_ms: float | None = None
    first_oral_b2v_ms: float | None = None
    end_stats: dict[str, Any] = {}

    while True:
        msg = ipc_rx.recv_json(timeout_ms=30000)
        if msg is None:
            raise TimeoutError(f"Timed out waiting for Strata IPC clause on {turn['turn_id']}")
        kind = msg.get("kind")
        if kind == "error":
            raise RuntimeError(f"Strata producer failed: {msg.get('text')}")
        if kind == "end":
            end_stats = msg
            break
        if kind not in {"preface", "oral"}:
            continue

        recv_ns = time.perf_counter_ns()
        text = str(msg.get("text", "")).strip()
        if not text:
            continue
        tone = str(msg.get("tone", "warm"))
        rate = str(msg.get("rate", "normal"))
        instruct = map_tone_rate_to_instruct(tone=tone, rate=rate)
        wav_c, synth_ms = backend._synthesize_clause(text, instruct)
        ready_ns = time.perf_counter_ns()

        if voice_ttfa_ms is None:
            voice_ttfa_ms = (ready_ns - recv_ns) / 1_000_000.0
            total_brain_to_voice_ms = (ready_ns - turn_t0_ns) / 1_000_000.0
        if kind == "oral" and first_oral_b2v_ms is None:
            first_oral_b2v_ms = (ready_ns - turn_t0_ns) / 1_000_000.0

        state = (
            DialogueState.SPEAKING_FILLER_BACKCHANNEL
            if kind == "preface"
            else DialogueState.SPEAKING_GROUNDED_ANSWER
        )
        frame_latencies_ms.extend(_push_pcm_to_bus(wav_c, bus, dialogue_state=state))
        clause_wavs.append(wav_c)
        clauses_meta.append(
            {"kind": kind, "text": text, "tone": tone, "rate": rate, "synth_ms": round(synth_ms, 2)}
        )

    audio_out = _concat_with_crossfade(clause_wavs)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio_out, TARGET_SAMPLE_RATE, subtype="PCM_16")
    duration_s = float(audio_out.size) / float(TARGET_SAMPLE_RATE)
    total_ms = (time.perf_counter_ns() - turn_t0_ns) / 1_000_000.0

    return {
        "turn_id": turn["turn_id"],
        "thinking": bool(turn["thinking"]),
        "prompt": turn["prompt"],
        "wav_path": str(out_wav),
        "duration_s": round(duration_s, 3),
        "strata_ttft_ms": round(float(end_stats.get("ttft_ms", 0.0)), 2),
        "preface_ms": (
            round(float(end_stats["preface_ms"]), 2)
            if end_stats.get("preface_ms") is not None
            else None
        ),
        "first_oral_clause_ms": round(float(end_stats.get("first_oral_clause_ms", 0.0)), 2),
        "strata_tok_per_s": round(float(end_stats.get("tok_per_s", 0.0)), 2),
        "completion_tokens": int(end_stats.get("completion_tokens", 0)),
        "voice_ttfa_ms": round(float(voice_ttfa_ms or total_ms), 2),
        "total_brain_to_voice_ms": round(float(total_brain_to_voice_ms or total_ms), 2),
        "first_oral_brain_to_voice_ms": round(
            float(first_oral_b2v_ms or total_brain_to_voice_ms or total_ms), 2
        ),
        "total_turn_ms": round(total_ms, 2),
        "clauses": clauses_meta,
        "spoken_text": " ".join(c["text"] for c in clauses_meta),
        "frame_latencies_ms": frame_latencies_ms,
        "peak_gpu1_vram_mib": round(
            max(
                torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0),
                float(snapshot_resources()["gpu1_used_mib"]),
            ),
            2,
        ),
    }


def _run_e2e_turn_alpha(
    backend: Any,
    turn: dict[str, Any],
    ipc_rx: SpanIPCChannel,
    bus: ShmAvatarBus,
    turn_t0_ns: int,
    out_wav: Path,
) -> dict[str, Any]:
    """Consume IPC clauses with `AlphaDuetaSpanBackend` via Context Span blocks."""
    import numpy as np
    import soundfile as sf
    import torch

    from arcuate.backends.alpha_duetaspan import FRAME_RATE_HZ, MAX_SPAN_TEXT_TOKENS, chunk_span_token_ids
    from contextspan.model import prefix_prefill as prefix
    from contextspan.model.sequence_convention import RET_TOKEN_ID, SPAN_CLOSE_ID, SPAN_OPEN_ID, TEXT_PAD

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(0)

    silent_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    skip_tokens = {TEXT_PAD, 0, 1, 2, RET_TOKEN_ID, SPAN_OPEN_ID, SPAN_CLOSE_ID}

    generated_chunks: list[np.ndarray] = []
    emitted_tokens: list[int] = []
    clauses_meta: list[dict[str, Any]] = []
    frame_latencies_ms: list[float] = []
    span_prefill_ms: list[float] = []

    first_clause_recv_ns: int | None = None
    first_oral_recv_ns: int | None = None
    voice_ttfa_ms: float | None = None
    total_brain_to_voice_ms: float | None = None
    first_oral_b2v_ms: float | None = None
    end_stats: dict[str, Any] | None = None
    heard_speech = False
    consecutive_silence = 0

    def _step_and_record(state: DialogueState) -> bool:
        nonlocal voice_ttfa_ms, total_brain_to_voice_ms, first_oral_b2v_ms
        pcm_out, tok_id, mimi_codes, step_ms = backend._step_audio_frame(silent_frame)
        frame_latencies_ms.append(step_ms)
        if pcm_out is None:
            return False
        generated_chunks.append(pcm_out)
        bus.push_frame(pcm_out, state, mimi_codes=mimi_codes)
        if tok_id is not None and tok_id not in skip_tokens:
            emitted_tokens.append(tok_id)
        rms = float(np.sqrt(np.mean(np.square(pcm_out))))
        is_speech = rms >= backend.speech_rms_threshold
        if is_speech:
            now_ns = time.perf_counter_ns()
            if voice_ttfa_ms is None and first_clause_recv_ns is not None:
                voice_ttfa_ms = (now_ns - first_clause_recv_ns) / 1_000_000.0
                total_brain_to_voice_ms = (now_ns - turn_t0_ns) / 1_000_000.0
            if first_oral_b2v_ms is None and first_oral_recv_ns is not None:
                first_oral_b2v_ms = (now_ns - turn_t0_ns) / 1_000_000.0
        return is_speech

    with torch.no_grad():
        # Step two silent user frames into active duplex stream after prefix was already prefilled.
        for _ in range(2):
            _, _, _, step_ms = backend._step_audio_frame(silent_frame)
            frame_latencies_ms.append(step_ms)

        max_gen_frames = int(round(backend.max_gen_seconds * FRAME_RATE_HZ))
        active_state = DialogueState.SPEAKING_GROUNDED_ANSWER

        while end_stats is None or len(generated_chunks) < max_gen_frames:
            # Drain any ready IPC clauses without blocking once speaking has started.
            poll_ms = 5 if (clauses_meta or end_stats is not None) else 30000
            msg = ipc_rx.recv_json(timeout_ms=poll_ms)
            while msg is not None:
                kind = msg.get("kind")
                if kind == "error":
                    raise RuntimeError(f"Strata producer failed: {msg.get('text')}")
                if kind == "end":
                    end_stats = msg
                    break
                if kind in {"preface", "oral"}:
                    recv_ns = time.perf_counter_ns()
                    if first_clause_recv_ns is None:
                        first_clause_recv_ns = recv_ns
                    if kind == "oral" and first_oral_recv_ns is None:
                        first_oral_recv_ns = recv_ns
                    text = str(msg.get("text", "")).strip()
                    if text:
                        active_state = (
                            DialogueState.SPEAKING_FILLER_BACKCHANNEL
                            if kind == "preface"
                            else DialogueState.SPEAKING_GROUNDED_ANSWER
                        )
                        ids = backend.spm.encode(text)
                        chunks = chunk_span_token_ids(ids, max_chunk_tokens=MAX_SPAN_TEXT_TOKENS)
                        for c_idx, chunk in enumerate(chunks):
                            p_ms = backend._inject_chunk(chunk)
                            span_prefill_ms.append(p_ms)
                            if c_idx < len(chunks) - 1:
                                _step_and_record(active_state)
                        clauses_meta.append(
                            {
                                "kind": kind,
                                "text": text,
                                "tone": str(msg.get("tone", "warm")),
                                "rate": str(msg.get("rate", "normal")),
                                "prefill_ms": round(sum(span_prefill_ms[-len(chunks) :]), 2),
                            }
                        )
                        consecutive_silence = 0
                msg = ipc_rx.recv_json(timeout_ms=0)

            if clauses_meta:
                is_speech = _step_and_record(active_state)
                if is_speech:
                    heard_speech = True
                    consecutive_silence = 0
                elif heard_speech and end_stats is not None:
                    consecutive_silence += 1
                    if consecutive_silence >= backend.silence_tail_frames:
                        break
            elif end_stats is not None:
                break

    audio_out = (
        np.concatenate(generated_chunks, axis=0).astype(np.float32, copy=False)
        if generated_chunks
        else np.zeros(0, dtype=np.float32)
    )
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio_out, TARGET_SAMPLE_RATE, subtype="PCM_16")
    duration_s = float(audio_out.size) / float(TARGET_SAMPLE_RATE)
    total_ms = (time.perf_counter_ns() - turn_t0_ns) / 1_000_000.0
    end_stats = end_stats or {}

    return {
        "turn_id": turn["turn_id"],
        "thinking": bool(turn["thinking"]),
        "prompt": turn["prompt"],
        "wav_path": str(out_wav),
        "duration_s": round(duration_s, 3),
        "strata_ttft_ms": round(float(end_stats.get("ttft_ms", 0.0)), 2),
        "preface_ms": (
            round(float(end_stats["preface_ms"]), 2)
            if end_stats.get("preface_ms") is not None
            else None
        ),
        "first_oral_clause_ms": round(float(end_stats.get("first_oral_clause_ms", 0.0)), 2),
        "strata_tok_per_s": round(float(end_stats.get("tok_per_s", 0.0)), 2),
        "completion_tokens": int(end_stats.get("completion_tokens", 0)),
        "voice_ttfa_ms": round(float(voice_ttfa_ms or (span_prefill_ms[0] if span_prefill_ms else total_ms)), 2),
        "total_brain_to_voice_ms": round(float(total_brain_to_voice_ms or total_ms), 2),
        "first_oral_brain_to_voice_ms": round(
            float(first_oral_b2v_ms or total_brain_to_voice_ms or total_ms), 2
        ),
        "total_turn_ms": round(total_ms, 2),
        "clauses": clauses_meta,
        "spoken_text": backend.spm.decode(emitted_tokens).strip(),
        "frame_latencies_ms": frame_latencies_ms,
        "span_prefill_latencies_ms": span_prefill_ms,
        "peak_gpu1_vram_mib": round(
            max(
                torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0),
                float(snapshot_resources()["gpu1_used_mib"]),
            ),
            2,
        ),
    }


def _run_e2e_stage(backend_key: str, out_dir: Path) -> None:
    """Child-process worker for Stage 4: 5 Live Strata :8010 E2E turns over ZeroMQ IPC."""
    _pin_gpu1_env()
    import torch

    from arcuate.backends.alpha_duetaspan import AlphaDuetaSpanBackend
    from arcuate.backends.beta_expressive import BetaExpressiveBackend

    snap_start = snapshot_resources()
    e2e_audio_dir = out_dir / "audio" / "e2e"
    e2e_audio_dir.mkdir(parents=True, exist_ok=True)

    backend: Any
    if backend_key == "beta":
        backend = BetaExpressiveBackend()
    elif backend_key == "alpha":
        backend = AlphaDuetaSpanBackend()
    else:
        raise ValueError(f"Unknown E2E backend_key: {backend_key!r}")

    backend.load()
    snap_loaded = snapshot_resources()

    bus = ShmAvatarBus(name=f"arcuate_e2e_{backend_key}", capacity_frames=512, create=True)
    ipc_tx = SpanIPCChannel(endpoint=IPC_ENDPOINT, mode="pair", bind=True)
    ipc_rx = SpanIPCChannel(endpoint=IPC_ENDPOINT, mode="pair", bind=False, rcv_timeout_ms=30000)
    client = StrataClient()

    turns_out: list[dict[str, Any]] = []
    try:
        for turn in E2E_TURNS:
            if backend_key == "alpha":
                from contextspan.model import prefix_prefill as prefix

                backend.reset()
                with torch.no_grad():
                    prefix.prefill_forced_steps(
                        backend.lm_gen,
                        backend._build_prefix_steps(tone="warm", rate="normal"),
                    )

            err_q: queue.Queue[BaseException] = queue.Queue()
            turn_t0_ns = time.perf_counter_ns()
            producer = threading.Thread(
                target=_run_strata_producer,
                args=(turn, client, ipc_tx, turn_t0_ns, err_q),
                daemon=True,
            )
            producer.start()

            out_wav = e2e_audio_dir / f"{backend_key}_{turn['turn_id']}.wav"
            if backend_key == "beta":
                res = _run_e2e_turn_beta(backend, turn, ipc_rx, bus, turn_t0_ns, out_wav)
            else:
                res = _run_e2e_turn_alpha(backend, turn, ipc_rx, bus, turn_t0_ns, out_wav)

            producer.join(timeout=5.0)
            if not err_q.empty():
                raise err_q.get()

            turns_out.append(res)
            print(
                f"[e2e:{backend_key}] {turn['turn_id']}: "
                f"ttft={res['strata_ttft_ms']:.1f}ms oral1={res['first_oral_clause_ms']:.1f}ms "
                f"voice_ttfa={res['voice_ttfa_ms']:.1f}ms b2v={res['total_brain_to_voice_ms']:.1f}ms "
                f"tok/s={res['strata_tok_per_s']:.1f}",
                flush=True,
            )
    finally:
        ipc_rx.close()
        ipc_tx.close()
        bus.close(unlink=True)
        backend.close()

    snap_end = snapshot_resources()
    payload = {
        "backend_key": backend_key,
        "backend_name": backend.name,
        "snap_start": snap_start,
        "snap_loaded": snap_loaded,
        "snap_end": snap_end,
        "turns": turns_out,
    }
    (out_dir / f"e2e_{backend_key}_raw.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def _run_e2e_score_stage(out_dir: Path) -> None:
    """Child-process worker to transcribe & score E2E WAVs with WhisperEvaluator."""
    _pin_gpu1_env()
    from arcuate.turn_ears import WhisperEvaluator

    evaluator = WhisperEvaluator()
    results: dict[str, list[dict[str, Any]]] = {}
    try:
        for backend_key in ("beta", "alpha"):
            raw_path = out_dir / f"e2e_{backend_key}_raw.json"
            if not raw_path.is_file():
                continue
            raw_doc = json.loads(raw_path.read_text(encoding="utf-8"))
            rows: list[dict[str, Any]] = []
            for turn in raw_doc["turns"]:
                wav_path = turn["wav_path"]
                asr = evaluator.transcribe(wav_path, language="en")
                acoustics = score_acoustics(
                    wav_path,
                    boundary_sec=(turn["duration_s"] * 0.5 if turn["duration_s"] >= 0.4 else None),
                )
                target_text = " ".join(
                    c["text"] for c in turn.get("clauses", []) if c.get("text")
                ).strip()
                target_words = [w for w in target_text.split() if len(w) >= 3][:8]
                fidelity = score_entity_fidelity(asr["text"], target_words)
                rows.append(
                    {
                        "turn_id": turn["turn_id"],
                        "asr_text": asr["text"],
                        "target_text": target_text,
                        "acoustics": acoustics,
                        "word_recall_sample": fidelity["entity_recall"],
                    }
                )
            results[backend_key] = rows
    finally:
        evaluator.close()

    (out_dir / "e2e_scorer_raw.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def _run_stage_subprocess(stage: str, out_dir: Path) -> dict[str, Any]:
    """Execute one GPU-heavy stage in an isolated child subprocess and verify GPU-1 cleanup."""
    before = snapshot_resources()
    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        stage,
        "--out-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, env=_build_child_env(), check=True)
    elapsed_s = time.perf_counter() - t0
    after = snapshot_resources()

    if after["gpu1_used_mib"] > 200:
        raise RuntimeError(
            f"GPU 1 did not return to idle after stage {stage!r}: {after['gpu1_used_mib']} MiB"
        )

    print(
        f"[orchestrator] stage={stage} done in {elapsed_s:.1f}s | "
        f"GPU0={before['gpu0_used_mib']}->{after['gpu0_used_mib']} MiB | "
        f"GPU1={before['gpu1_used_mib']}->{after['gpu1_used_mib']} MiB | "
        f"RAM_avail={before['host_mem_avail_mib']:.0f}->{after['host_mem_avail_mib']:.0f} MiB",
        flush=True,
    )
    return {
        "stage": stage,
        "elapsed_s": round(elapsed_s, 2),
        "before": before,
        "after": after,
    }


def _aggregate_backend_summary(
    raw_doc: dict[str, Any],
    scored_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate overall, per-category, and latency percentile metrics for one backend."""
    raw_by_id = {r["case_id"]: r for r in raw_doc["cases"]}
    all_frame_lat: list[float] = []
    all_prefill_lat: list[float] = []

    categories: dict[str, list[dict[str, Any]]] = {}
    for s in scored_rows:
        cid = s["case_id"]
        raw = raw_by_id[cid]
        merged = {**raw, **s}
        categories.setdefault(s["category"], []).append(merged)
        all_frame_lat.extend(raw.get("frame_latencies_ms", []))
        all_prefill_lat.extend(raw.get("span_prefill_latencies_ms", []))

    def _agg_subset(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {}
        barge_items = [x for x in items if x.get("barge_in") is not None]
        seams = [x["acoustics"]["seam_jerk"] for x in items if x["acoustics"]["seam_jerk"] is not None]
        summary: dict[str, Any] = {
            "count": n,
            "entity_wer_mean": round(float(statistics.mean(x["fidelity"]["entity_wer"] for x in items)), 4),
            "span_em_rate": round(float(statistics.mean(x["fidelity"]["span_em"] for x in items)), 4),
            "entity_recall_mean": round(float(statistics.mean(x["fidelity"]["entity_recall"] for x in items)), 4),
            "ttfa_ms_mean": round(float(statistics.mean(x["ttfa_ms"] for x in items)), 2),
            "ttfa_ms_p50": round(_percentile(sorted(x["ttfa_ms"] for x in items), 50.0), 2),
            "ttfa_ms_p95": round(_percentile(sorted(x["ttfa_ms"] for x in items), 95.0), 2),
            "total_synth_ms_mean": round(float(statistics.mean(x["total_synth_ms"] for x in items)), 2),
            "duration_s_mean": round(float(statistics.mean(x["duration_s"] for x in items)), 3),
            "rtf_mean": round(float(statistics.mean(x["rtf"] for x in items)), 4),
            "f0_mean_hz": round(float(statistics.mean(x["acoustics"]["f0_mean_hz"] for x in items)), 2),
            "f0_std_hz_mean": round(float(statistics.mean(x["acoustics"]["f0_std_hz"] for x in items)), 2),
            "f0_iqr_hz_mean": round(float(statistics.mean(x["acoustics"]["f0_iqr_hz"] for x in items)), 2),
            "rms_db_mean": round(float(statistics.mean(x["acoustics"]["rms_db"] for x in items)), 2),
            "seam_jerk_mean": round(float(statistics.mean(seams)), 2) if seams else None,
            "peak_gpu1_vram_mib_max": round(max(float(x["peak_gpu1_vram_mib"]) for x in items), 2),
            "host_ram_delta_mib_max": round(max(float(x["host_ram_delta_mib"]) for x in items), 2),
        }
        if barge_items:
            stops = [
                float(x["barge_in"]["stop_latency_ms"])
                for x in barge_items
                if x["barge_in"].get("stop_latency_ms") is not None
            ]
            summary["barge_in_stop_ms_mean"] = round(float(statistics.mean(stops)), 2) if stops else None
            summary["barge_in_within_40ms_rate"] = round(
                float(statistics.mean(1.0 if x["barge_in"]["within_40ms"] else 0.0 for x in barge_items)),
                4,
            )
            summary["barge_in_clean_halt_rate"] = round(
                float(statistics.mean(1.0 if x["barge_in"]["clean_halt"] else 0.0 for x in barge_items)),
                4,
            )
            summary["barge_in_residual_ratio_mean"] = round(
                float(statistics.mean(x["barge_in"]["residual_energy_ratio"] for x in barge_items)),
                5,
            )
        return summary

    all_merged = [item for sub in categories.values() for item in sub]
    non_barge_merged = [item for cat, sub in categories.items() if cat != "barge_in_resumption" for item in sub]
    return {
        "backend_name": raw_doc["backend_name"],
        "load_ms": raw_doc["load_ms"],
        "load_gpu1_vram_mib": raw_doc["load_gpu1_vram_mib"],
        "load_torch_alloc_mib": raw_doc["load_torch_alloc_mib"],
        "overall": _agg_subset(all_merged),
        "overall_non_barge_in": _agg_subset(non_barge_merged),
        "by_category": {cat: _agg_subset(sub) for cat, sub in categories.items()},
        "frame_latency_ms": _summarize_series(all_frame_lat),
        "span_prefill_latency_ms": _summarize_series(all_prefill_lat),
    }


def _render_report(metrics_doc: dict[str, Any]) -> str:
    """Render a comprehensive Markdown Sprint-1 Shootout report."""
    b_sum = metrics_doc["backends"]["beta"]
    a_sum = metrics_doc["backends"]["alpha"]
    bo = b_sum["overall"]
    ao = a_sum["overall"]
    bnb = b_sum["overall_non_barge_in"]
    anb = a_sum["overall_non_barge_in"]

    lines: list[str] = [
        "# Project Arcuate — Sprint 1 Benchmark Shootout Report",
        "",
        "## 1. Executive Summary (20-Case IF-Bench, GPU 1 Isolated)",
        "",
        f"- **Whisper Scorer Model:** `{metrics_doc['scorer']['whisper_model']}` on GPU 1 (`cuda:0` via `CUDA_VISIBLE_DEVICES=1`)",
        f"- **GPU 0 Safety Check (`Strata` :8010):** Initial `{metrics_doc['gpu0_guardrail']['initial_mib']} MiB` -> Final `{metrics_doc['gpu0_guardrail']['final_mib']} MiB` (Delta `{metrics_doc['gpu0_guardrail']['delta_mib']:+d} MiB`)",
        "",
        "| Metric | Architecture Beta (`Qwen3-TTS-1.7B-CustomVoice` + `TurnEars`) | Architecture Alpha (`DuetaSpan-7B`) |",
        "| --- | ---: | ---: |",
        f"| Entity-WER (all 20, lower better) | {bo['entity_wer_mean']:.4f} | {ao['entity_wer_mean']:.4f} |",
        f"| Entity-WER (15 non-barge-in, lower better) | {bnb['entity_wer_mean']:.4f} | {anb['entity_wer_mean']:.4f} |",
        f"| Span-EM Rate (all 20) | {bo['span_em_rate']*100:.1f}% | {ao['span_em_rate']*100:.1f}% |",
        f"| Span-EM Rate (15 non-barge-in) | {bnb['span_em_rate']*100:.1f}% | {anb['span_em_rate']*100:.1f}% |",
        f"| Entity Recall (all 20) | {bo['entity_recall_mean']*100:.1f}% | {ao['entity_recall_mean']*100:.1f}% |",
        f"| Entity Recall (15 non-barge-in) | {bnb['entity_recall_mean']*100:.1f}% | {anb['entity_recall_mean']*100:.1f}% |",
        f"| Voice TTFA Mean / p50 / p95 (ms) | {bo['ttfa_ms_mean']:.1f} / {bo['ttfa_ms_p50']:.1f} / {bo['ttfa_ms_p95']:.1f} | {ao['ttfa_ms_mean']:.1f} / {ao['ttfa_ms_p50']:.1f} / {ao['ttfa_ms_p95']:.1f} |",
        f"| Real-Time Factor (RTF, lower better) | {bo['rtf_mean']:.3f} | {ao['rtf_mean']:.3f} |",
        f"| F0 Mean / Std / IQR (Hz) | {bo['f0_mean_hz']:.1f} / {bo['f0_std_hz_mean']:.1f} / {bo['f0_iqr_hz_mean']:.1f} | {ao['f0_mean_hz']:.1f} / {ao['f0_std_hz_mean']:.1f} / {ao['f0_iqr_hz_mean']:.1f} |",
        f"| RMS Level Mean (dBFS) | {bo['rms_db_mean']:.2f} | {ao['rms_db_mean']:.2f} |",
        f"| Mid-Turn Seam Jerk (dB+st) | {bo['seam_jerk_mean']:.2f} | {ao['seam_jerk_mean']:.2f} |",
        f"| Load Time (ms) | {b_sum['load_ms']:.1f} | {a_sum['load_ms']:.1f} |",
        f"| Peak GPU-1 VRAM (MiB) | {bo['peak_gpu1_vram_mib_max']:.1f} | {ao['peak_gpu1_vram_mib_max']:.1f} |",
        f"| Max Host RAM Delta (MiB) | {bo['host_ram_delta_mib_max']:.1f} | {ao['host_ram_delta_mib_max']:.1f} |",
        "",
        "## 2. Per-Category Breakdown (4 IF-Bench Categories, 5 Cases Each)",
        "",
        "| Category | Backend | Entity-WER | Span-EM | Entity Recall | TTFA Mean (ms) | RTF | F0 IQR (Hz) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cat in ("nonce_entities", "numeric_dates", "emotion_directives", "barge_in_resumption"):
        for label, csum in (("Beta", b_sum["by_category"][cat]), ("Alpha", a_sum["by_category"][cat])):
            lines.append(
                f"| `{cat}` | {label} | {csum['entity_wer_mean']:.4f} | "
                f"{csum['span_em_rate']*100:.1f}% | {csum['entity_recall_mean']*100:.1f}% | "
                f"{csum['ttfa_ms_mean']:.1f} | {csum['rtf_mean']:.3f} | {csum['f0_iqr_hz_mean']:.1f} |"
            )

    b_barge = b_sum["by_category"]["barge_in_resumption"]
    a_barge = a_sum["by_category"]["barge_in_resumption"]
    lines.extend(
        [
            "",
            "### Barge-In Resumption Details (`barge_in_at_s = 1.6 s`)",
            "",
            "| Backend | Mean Stop Latency (ms) | Within 40 ms | Clean Halt Rate | Residual Energy Ratio |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| Beta | {b_barge['barge_in_stop_ms_mean']:.2f} | {b_barge['barge_in_within_40ms_rate']*100:.1f}% | {b_barge['barge_in_clean_halt_rate']*100:.1f}% | {b_barge['barge_in_residual_ratio_mean']:.5f} |",
            f"| Alpha | {a_barge['barge_in_stop_ms_mean']:.2f} | {a_barge['barge_in_within_40ms_rate']*100:.1f}% | {a_barge['barge_in_clean_halt_rate']*100:.1f}% | {a_barge['barge_in_residual_ratio_mean']:.5f} |",
            "",
            "## 3. Frame & Span/Clause Latency Percentiles (`p50 / p95 / p99`)",
            "",
            "| Metric | Backend | Count | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m_name, key in (
        ("80 ms Frame / ShmBus Step", "frame_latency_ms"),
        ("Span Prefill / Clause Synth", "span_prefill_latency_ms"),
    ):
        for label, sum_obj in (("Beta", b_sum[key]), ("Alpha", a_sum[key])):
            lines.append(
                f"| {m_name} | {label} | {sum_obj['count']} | {sum_obj['mean']:.3f} | "
                f"{sum_obj['p50']:.3f} | {sum_obj['p95']:.3f} | {sum_obj['p99']:.3f} | {sum_obj['max']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 4. VRAM, Host RAM & Subprocess Isolation Audit",
            "",
            "| Stage | Elapsed (s) | GPU 0 Before->After (MiB) | GPU 1 Before->After (MiB) | Host Avail RAM Before->After (MiB) |",
            "| --- | ---: | --- | --- | --- |",
        ]
    )
    for st in metrics_doc["stages"]:
        b, a = st["before"], st["after"]
        lines.append(
            f"| `{st['stage']}` | {st['elapsed_s']:.1f} | {b['gpu0_used_mib']} -> {a['gpu0_used_mib']} | "
            f"{b['gpu1_used_mib']} -> {a['gpu1_used_mib']} | "
            f"{b['host_mem_avail_mib']:.0f} -> {a['host_mem_avail_mib']:.0f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Live Strata `:8010` End-to-End Voice Turns (`SpanIPCChannel` -> GPU 1)",
            "",
            "| Backend | Turn ID | Thinking | Strata TTFT (ms) | Preface (ms) | 1st Oral Clause (ms) | Strata tok/s | Voice TTFA (ms) | Total Brain-to-Voice (ms) | 1st Oral B2V (ms) | Audio Dur (s) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bk in ("beta", "alpha"):
        e2e_doc = metrics_doc["e2e"].get(bk, {})
        for t in e2e_doc.get("turns", []):
            pref = f"{t['preface_ms']:.1f}" if t.get("preface_ms") is not None else "-"
            lines.append(
                f"| {bk.capitalize()} | `{t['turn_id']}` | `{t['thinking']}` | "
                f"{t['strata_ttft_ms']:.1f} | {pref} | {t['first_oral_clause_ms']:.1f} | "
                f"{t['strata_tok_per_s']:.1f} | {t['voice_ttfa_ms']:.1f} | "
                f"{t['total_brain_to_voice_ms']:.1f} | {t['first_oral_brain_to_voice_ms']:.1f} | {t['duration_s']:.2f} |"
            )

    lines.extend(["", "## 6. Concrete Error & Failure Examples from Whisper Transcripts", ""])
    for bk, label in (("beta", "Architecture Beta"), ("alpha", "Architecture Alpha")):
        misses = [
            row
            for row in metrics_doc["scorer"]["scored"][bk]
            if row["fidelity"]["missed"]
        ]
        lines.append(f"### {label} ({len(misses)} / 20 cases with >=1 missed target entity)")
        lines.append("")
        if not misses:
            lines.append("- None: all 20 cases matched every target entity.")
            lines.append("")
        else:
            for row in misses[:6]:
                lines.append(
                    f"- **`{row['case_id']}` (`{row['category']}`)** — Missed: `{row['fidelity']['missed']}` | "
                    f"Entity-WER: `{row['fidelity']['entity_wer']:.3f}`"
                )
                lines.append(f"  - Brain text: `{row['brain_oral_text']}`")
                if row.get("spoken_ledger_text"):
                    lines.append(f"  - Spoken ledger: `{row['spoken_ledger_text']}`")
                lines.append(f"  - Whisper ASR: `{row['asr_text']}`")
            lines.append("")

    lines.extend(
        [
            "## 7. Sprint 2 Engineering Recommendations",
            "",
            "1. **Primary Mouth Selection & Streaming Synthesis:** Use `Qwen3-TTS-12Hz-1.7B-CustomVoice` (Beta) as the high-fidelity grounded mouth for Sprint 2, and replace whole-clause blocking `generate_custom_voice` calls with true chunked streaming codec emission (or `vLLM-Omni` / incremental decoder frames) to cut Voice TTFA from multi-hundred-millisecond clause generation down to `<150 ms`.",
            "2. **True Real-Time Barge-In Canceling:** Wire `TurnEars` (`turn-1-mini v2`) directly into an active synthesis cancellation loop during clause decoding (aborting `generate` on `int >= 0.5` instead of truncating post-clause) while preserving `ShmAvatarBus.flush_on_barge_in()` sub-millisecond ring flushing.",
            "3. **DuetaSpan-7B Fidelity Gap Mitigation (if keeping full-duplex Alpha):** Address entity hallucinations/drops observed on `nonce_entities` and `numeric_dates` (either via stricter `<span_open>...<span_close>` decoding constraints, lower `temp_text`, or hybrid routing where Beta handles high-entity grounded turns and Alpha handles low-latency backchannels).",
            "4. **Strata Single-Stream Protocol Refinement:** Enforce short Clause #1 punctuation/comma breaks in `StrataClient` so `first_oral_clause_ms` stays under `350 ms` on fast turns and `<preface>` streams reliably within `~300 ms` on thinking turns.",
            "",
        ]
    )
    return "\n".join(lines)


def aggregate_and_report(
    out_dir: Path,
    report_path: Path,
    stage_telemetry: list[dict[str, Any]],
    initial_snap: dict[str, Any],
    final_snap: dict[str, Any],
) -> dict[str, Any]:
    """Combine Beta, Alpha, Scorer, and E2E raw files into final JSON & Markdown report."""
    beta_raw = json.loads((out_dir / "beta_raw.json").read_text(encoding="utf-8"))
    alpha_raw = json.loads((out_dir / "alpha_raw.json").read_text(encoding="utf-8"))
    scorer_raw = json.loads((out_dir / "scorer_raw.json").read_text(encoding="utf-8"))

    e2e_beta = (
        json.loads((out_dir / "e2e_beta_raw.json").read_text(encoding="utf-8"))
        if (out_dir / "e2e_beta_raw.json").is_file()
        else {}
    )
    e2e_alpha = (
        json.loads((out_dir / "e2e_alpha_raw.json").read_text(encoding="utf-8"))
        if (out_dir / "e2e_alpha_raw.json").is_file()
        else {}
    )
    e2e_scorer = (
        json.loads((out_dir / "e2e_scorer_raw.json").read_text(encoding="utf-8"))
        if (out_dir / "e2e_scorer_raw.json").is_file()
        else {}
    )

    metrics_doc: dict[str, Any] = {
        "gpu0_guardrail": {
            "initial_mib": initial_snap["gpu0_used_mib"],
            "final_mib": final_snap["gpu0_used_mib"],
            "delta_mib": int(final_snap["gpu0_used_mib"]) - int(initial_snap["gpu0_used_mib"]),
        },
        "stages": stage_telemetry,
        "backends": {
            "beta": _aggregate_backend_summary(beta_raw, scorer_raw["scored"]["beta"]),
            "alpha": _aggregate_backend_summary(alpha_raw, scorer_raw["scored"]["alpha"]),
        },
        "scorer": scorer_raw,
        "e2e": {
            "beta": e2e_beta,
            "alpha": e2e_alpha,
            "scored": e2e_scorer,
        },
    }

    (out_dir / "shootout_metrics.json").write_text(
        json.dumps(metrics_doc, indent=2), encoding="utf-8"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(metrics_doc), encoding="utf-8")
    return metrics_doc


def run_orchestrator(out_dir: Path, report_path: Path) -> None:
    """Run all Sprint-1 shootout stages sequentially in isolated GPU-1 subprocesses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    initial_snap = snapshot_resources()
    print(f"[orchestrator] Initial snapshot: {initial_snap}", flush=True)

    # 1. Deterministic 20-case IF-Bench dataset generation (CPU only).
    cases = build_if_bench_dataset(out_dir / "dataset")
    print(f"[orchestrator] Built {len(cases)} IF-Bench cases under {out_dir / 'dataset'}", flush=True)

    stage_telemetry: list[dict[str, Any]] = []
    for stage in ("beta", "alpha", "score", "e2e_beta", "e2e_alpha", "e2e_score"):
        stage_telemetry.append(_run_stage_subprocess(stage, out_dir))

    final_snap = snapshot_resources()
    aggregate_and_report(out_dir, report_path, stage_telemetry, initial_snap, final_snap)
    print(f"[orchestrator] Shootout complete. Report: {report_path}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting both full orchestration and isolated `--stage` execution."""
    parser = argparse.ArgumentParser(description="Project Arcuate Sprint-1 Benchmark Shootout")
    parser.add_argument(
        "--stage",
        choices=("all", "beta", "alpha", "score", "e2e_beta", "e2e_alpha", "e2e_score"),
        default="all",
        help="Run full sequential orchestrator ('all') or a single child subprocess stage.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for dataset, WAVs, and raw/aggregated JSON artifacts.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output Markdown report path.",
    )
    args = parser.parse_args(argv)

    if args.stage == "all":
        run_orchestrator(args.out_dir, args.report_path)
    elif args.stage in ("beta", "alpha"):
        _run_backend_stage(args.stage, args.out_dir)
    elif args.stage == "score":
        _run_scorer_stage(args.out_dir)
    elif args.stage == "e2e_beta":
        _run_e2e_stage("beta", args.out_dir)
    elif args.stage == "e2e_alpha":
        _run_e2e_stage("alpha", args.out_dir)
    elif args.stage == "e2e_score":
        _run_e2e_score_stage(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
