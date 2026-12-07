# Plato's Key Quickstart — Sub-Microsecond Latent Bridges for Live Voice + LLMs

**Attach a 512-byte `bfloat16` Platonic Key sideband to any local reasoning LLM + neural TTS stack in 5 minutes — with `+0 MiB` VRAM overhead on the LLM GPU.**

---

## Why Use Plato's Key?

Standard real-time voice agents serialize the LLM's internal state down to UTF-8 text and discrete style tags (`<oral tone="warm">`), throwing away continuous focal stress, epistemic uncertainty, and acoustic emotion. At the other extreme, training end-to-end speech-LMs with gradient descent (`SGD LoRA`) often destroys entity recall (`Entity-WER` `0.1050 -> 0.4367` in our `OS-MAPS` benchmarks).

**Plato's Key** solves both walls without fine-tuning the LLM or TTS checkpoints:
1. **Sink-Guarded Whitened Procrustes (`Ear-to-Brain` + `Brain-to-Voice`):** Aligns frozen mid-depth hidden states (`20%–80%` depth, avoiding Position-0 attention sinks) via a closed-form orthogonal rotation $R = U V^\top$ compressed to **256 principal components in `bfloat16` (`512` bytes, 8 cache lines)** with CRC-32 checksums.
2. **Slot-Isolated Virtual Prefixes ($K=6$):** Injects rotated latent prosody exclusively into virtual style/instruct slots before text tokens, keeping spoken word intelligibility sharp (`0.0419` WER vs. `1.13–1.20` with naive prefill injection).
3. **Zero-Copy `/dev/shm` Tap Ring (`4.12 us` mean RTT):** Copies `512` bytes out of GPU 0's CUDA decode graph into shared memory via a pinned `mapped(...)` host pointer with zero stream sync barriers.
4. **5-Class Real-Human `WavLM` Ear (`77.31%` zero-shot / `83.33%` 3-shot unseen speakers):** Replaces Whisper's phonetically compressed acoustic embeddings with mid-depth `WavLM-base-plus` Layer 6 features + a neutral prior to stop calm speech from triggering false sadness.
5. **Streaming Audio Hygiene:** Combines **14 ms raised-cosine WOLA crossfades** across neural codec chunk seams (`-47.3%` jump ratio), sub-millisecond RBJ studio EQ (`-2.0 dB` @ 3.8 kHz buzz cut, `+1.2 dB` @ 185 Hz warmth), and an **audibility-clock spoken barge-in ledger**.

---

## Hardware & Software Prerequisites

- **Tested Topology:** Dual NVIDIA RTX 3090 (24 GiB each):
  - **GPU 0:** Frozen reasoning LLM (`Qwen4-35B-A3B` via `Strata` on `http://127.0.0.1:8010`, e.g., with **DFlash-2** speculative decoding).
  - **GPU 1:** Speech/Hearing runtime (`Qwen3-TTS-12Hz-1.7B-Base` / `CustomVoice`, `Whisper large-v3-turbo`, `WavLM-base-plus`, CPU `turn-1-mini` + optional CPU `Kokoro-82M ONNX`).
- Works equally well in **single-GPU** setups (with smaller LLMs or CPU `Kokoro-82M ONNX`) or **CPU mock mode** (`--mock`).

---

## 1. Run Live Voice Studio + Platonic Bridge

```bash
# 1. Activate environment (pinned to GPU 1 so GPU 0 LLM stays untouched)
bash scripts/run_live_voice.sh --host 0.0.0.0 --port 8020 --strata-url http://127.0.0.1:8010
```

Open **`http://127.0.0.1:8020/`** in Chrome/Edge, or expose HTTPS over LAN for mobile iOS/Android Safari/Chrome microphones:

```bash
bash scripts/run_mobile_https.sh
# -> Open https://<YOUR-LAN-IP>:8443 and accept the local self-signed cert once
```

Inside the **Arcuate Call PWA**:
- **Voice Studio Drawer:** Switch between **Qwen3-1.7B Base Clone**, **Qwen3-1.7B CustomVoice**, and **Kokoro-82M ONNX** across 8 curated voices, or record/upload a 6-second sample to clone a new voice on demand.
- **Effort Router:** Set `Auto` / `Fast` / `Deep` / `Agentic` (`< 0.2 ms` router chooses direct fast path, `<think>` deep reasoning with cached floor-claim fillers, or live workspace/command tools with spoken approval).
- **Target-Speaker Lock:** Click **Quick 10s Enroll** and toggle **Speaker Lock** to ignore background speakers (`WavLM` + spectral gate).
- **Research X-Ray Drawer:** Toggle `Platonic Lossless` vs. `Chained Baseline` A/B live mid-call and inspect `512`-B CRC-32 tap RTTs and vocal affect telemetry in real time.

---

## 2. Wire Plato's Key Into Your Own Stack (3 Core Snippets)

### A. Fit & Pack a 512-B Procrustes Chart Between Two Representations

```python
import numpy as np
from arcuate.platonic.procrustes import fit_whitened_procrustes, project_whitened

# H_brain: [N, D_brain] from 20-80% depth non-sink tokens (exclude pos 0 / EOS!)
# H_voice: [N, D_voice] paired TTS instruct/style targets
chart = fit_whitened_procrustes(
    H_brain, H_voice, alpha=0.5, gamma=5e-2, rank=256
)

# Encode a single turn-pooled vector into 512 bytes (256 x bfloat16) + CRC32
key_256 = project_whitened(h_turn_pooled, chart)  # [256] float32
```

### B. Inject Into Isolated Virtual Slots (Zero Word Hallucination)

Instead of adding delta vectors to `inputs_embeds` across spoken text tokens (which raises WER above `1.10`), prepend into dedicated virtual style slots:

```python
from arcuate.platonic.slot_isolated_tts import load_slot_prefix_chart

slot_chart = load_slot_prefix_chart("results/sprint10_13/slot_prefix_chart_35b.pt")
prefix_embeds = slot_chart.predict_prefix(key_256)  # [1, 11, 2048] with [e_open, V_k, e_close]
backend.set_active_platonic_prefix(prefix_embeds)
backend.stream_clause_audio("Let's inspect the trace together.", tone="warm", rate="normal", on_pcm_chunk=emit)
```

### C. Decode Vocal Affect Without Whisper False-Sadness

```python
from arcuate.platonic.wavlm_ear_bridge import WavLMFeatureExtractor, load_wavlm_ear_chart

ear_chart = load_wavlm_ear_chart("results/sprint14_paper/wavlm_ear_chart_5class.pt")
extractor = WavLMFeatureExtractor(selected_layers=ear_chart.selected_layers, device="cuda:0")
feat = extractor.extract_features(mic_pcm_16k, sr=16000)
pkt_bytes, crc32 = ear_chart.encode_packet_bytes(feat)  # 512 B bf16
emotion, confidence, probs = ear_chart.decode_affect_from_packet_bytes(
    pkt_bytes, expected_crc32=crc32, apply_neutral_prior=True
)
```

---

## 3. Reproduce Verification Benchmarks

```bash
# Full CPU unit & integration regression suite (no GPU needed)
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest tests/ -q

# Paper claim-to-JSON audit + LaTeX static check
CUDA_VISIBLE_DEVICES="" .venv/bin/python paper/audit_claims.py
CUDA_VISIBLE_DEVICES="" .venv/bin/python paper/validate_latex.py

# Full-duplex live E2E duet stress suite against running :8020 server
.venv/bin/python -m arcuate.bench.overnight_duet_stress --url ws://127.0.0.1:8020/ws
```
