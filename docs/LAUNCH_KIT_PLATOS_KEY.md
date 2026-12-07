# Plato's Key & Project Arcuate — Open-Source Launch Kit

Publication-ready announcements, threads, Hugging Face cards, and checklists for **6up Labs** to share **Plato's Key** (`512`-byte `bfloat16` geometric LLM $\leftrightarrow$ TTS/Ear bridges) and **Project Arcuate** with the open-source AI community. Every number below comes directly from verified benchmark artifacts in `results/`.

---

## 1. Hacker News (`Show HN`) Draft

**Title:**
> Show HN: Breaking UTF-8 serialization between LLMs and TTS with a 512-byte Platonic Key (dual 3090s)

**Body:**
> Hi HN,
>
> We built **Project Arcuate** (6up Labs) to test a simple question: can two consumer RTX 3090s run a frontier 35B reasoning LLM (`Qwen4-35B-A3B` via Strata + DFlash-2 on GPU 0) and a high-fidelity streaming voice/hearing stack (`Qwen3-TTS-1.7B`, `Whisper large-v3-turbo`, `WavLM-base-plus`, `turn-1-mini` on GPU 1) in true full-duplex — without the classic UTF-8 text bottleneck or cloud APIs?
>
> Instead of fine-tuning an end-to-end speech-LM with gradient descent (which caused severe entity forgetting in our ablations: `Entity-WER` jumped `0.1050 -> 0.4367` under 300-step SGD LoRA), we implemented **Plato's Key** + **Woodbury Null-Space Imprinting**:
>
> - **4.12 us `/dev/shm` GPU-0 Tap (`+0 MiB` VRAM delta):** A pinned `cudaHostAllocMapped` pointer inside GPU 0's CUDA decode graph projects Layer-24 non-sink hidden states via whitened orthogonal Procrustes into `256` `bfloat16` components (`512` bytes + CRC-32; `160/160` verified frames @ `146.2 tok/s`).
> - **Slot-Isolated Virtual Prefixes ($K=6$):** Injecting latent deltas across spoken text tokens corrupts speech (`WER 1.11–1.20`). Mapping the 512-B key strictly into $K=6$ dedicated style slots preserves clean articulation (`0.0419` WER across $N=64$ 4-fold OOS eval), while turn-locked pooling removes single-token lexical jitter (`0.6223 -> 0.8939` cumulative cosine by token 20).
> - **5-Class `WavLM` Ear Bridge:** Whisper encoder centroids compress paralinguistic cues (`25.0–29.2%` on unseen TTS voices). `WavLM-base-plus` Layer 6 + a calibrated neutral prior reaches `77.31%` zero-shot Top-1 (`95.83%` neutral specificity, `4.17%` false-sad) and `83.33%` 3-shot personalized Top-1 in `14.41 ms` across `N=216` unseen `RAVDESS` human utterances.
> - **Studio Streaming DSP & Full-Duplex Hygiene:** Causal streaming (`57.2 ms` p50 `B2-Optimal` TTFA) upgraded with `14 ms` raised-cosine WOLA chunk blending (`-47.3%` packet discontinuity `14.09 -> 7.43`), sub-ms RBJ studio EQ (`-23%` 3–5.5 kHz buzz), `Qwen3-TTS-1.7B-Base` x-vector cloning (`0.0511` WER), optional zero-VRAM `Kokoro-82M ONNX` (`0.124` RTF), and `< 0.2 ms` WS/shm spoken barge-in flush with word-level heard-transcript truncation.
>
> **Honest boundaries:** Exact code, commands, and numbers still use a deterministic bimodal UTF-8 ledger (no textless telepathy); and in our $N=64$ 35B audio evaluation, turn-locked pooling beats shuffled donor controls cleanly on high-contrast shifts (`87.5%` win rate on `excited`), while shared instruct-slot anchoring keeps subtle nuances (`warm`/`calm`) tight (`p=0.2999` overall).
>
> Quickstart, reproducible benchmarks, claim-audited LaTeX paper (`paper/main.tex`), and live PWA Voice Studio are all included in the repo (`docs/PLATO_KEY_QUICKSTART.md`). Happy to dive into CUDA-graph mapped taps, Procrustes whitening, or Kokoro/Qwen3 codec streaming in the comments!

---

## 2. Reddit (`r/LocalLLaMA` & `r/MachineLearning`) Draft

**Title (`r/LocalLLaMA`):**
> [Project + Paper] Project Arcuate: Local Qwen4-35B-A3B (DFlash-2) + 512-byte Platonic Key voice bridge + on-demand Qwen3-TTS cloning & Kokoro ONNX on 2× RTX 3090s (zero GPU 0 overhead)

**Highlights Post:**
- **Hardware split:** GPU 0 stays `100%` dedicated to `Qwen4-35B-A3B` (`140.4 tok/s` fast / `174.9 tok/s` `<think>` with DFlash-2); GPU 1 runs `Qwen3-TTS-Base` + `CustomVoice` + `Whisper large-v3-turbo` + `WavLM-base-plus` (`11,983 MiB` VRAM, leaving `12.6 GiB` headroom), plus optional `Kokoro-82M ONNX` on CPU (`0.124` shootout / `0.191` live E2E RTF).
- **Live Dual-GPU Full-Duplex Stress (`results/overnight_s15_20/duet_stress_report.json` — 9/9 checks passing):** `0.24 ms` deep floor claim, `0.17 ms` agentic tool floor claim (with real workspace/command tool calls + artifacts), `0.1553 ms` server spoken barge-in flush, `0.40–2.22 ms` mid-call engine switching (`221.58 ms` CustomVoice / `445.39 ms` Base Clone TTFA), and live `WavLM`-backed `TargetSpeakerLock`.
- **Why Qwen3-TTS-1.7B-Base `x_vector_only=True` won our Voice Shootout (`results/overnight_s15_20/sprint16_voice_shootout.json`):** Multi-utterance ICL prompts hallucinated/echoed reference text (`1.2277` WER). Switching to x-vector speaker conditioning cut WER by **`95.8%`** down to **`0.0511`** (`88.51 ms` TTFA, `0.471` RTF), while `14 ms` WOLA + RBJ studio EQ cut `CustomVoice` block discontinuities by **`47.3%`** (`14.09 -> 7.43`).
- **Woodbury vs. SGD LoRA (`IF-Bench`):** Closed-form 5-layer Woodbury sleep consolidation solved in `488.2 ms` (`+0 ms` runtime overhead) vs. `0.4367` Entity-WER forgetting under 300-step SGD LoRA (`99.9992%` retention across 3 wake/sleep cycles).
- **Try it yourself:** Full-duplex PWA (`Voice Studio` 8 voices + 6s mic cloner, `Effort Router`, `Target-Speaker Lock`), LAN mobile HTTPS (`scripts/run_mobile_https.sh`), and Discord voice daemon (`hermes-agent`).

---

## 3. X / Twitter Technical Thread (6 Posts)

1. **1/6:** Why do local voice agents feel either slow, robotic, or forgetful? Serialization collapses LLM latent states into text tags—and naive SGD LoRA forgets entities (`0.1050 -> 0.4367` WER). Today 6up Labs is sharing **Project Arcuate** & **Plato's Key**: a `512`-byte `bf16` geometric bridge between `Qwen4-35B-A3B` and streaming neural audio on 2× RTX 3090s.
2. **2/6:** Instead of copying tensors over sockets or eating GPU 0 VRAM, a pinned `cudaHostAllocMapped` pointer inside `Strata`'s CUDA decode graph drops Layer-24 256-PC `bf16` keys into `/dev/shm` in **`4.12 us`** (`160/160` CRC-32 passes, `+0 MiB` GPU 0 delta).
3. **3/6:** Key discovery (`Sprints 5–14`): injecting latent vectors across spoken text tokens ruins TTS (`WER 1.13`), and single-token Layer-24 vectors have heavy lexical jitter (`cos = 0.6223`). Solution: **turn-locked cumulative pooling** (`0.8939` by tok 20) into **$K=6$ isolated virtual style slots** + **lexical null-space stress** -> **`0.0419` WER** & `87.5%` excited win rate (`N=64` OOS eval).
4. **4/6:** Your AI also needs real ears without false sadness: Whisper encoder centroids collapsed to `25–29%` on unseen voices. Switching to **WavLM-base-plus Layer 6** + neutral prior hits **`77.31%` zero-shot** (`95.83%` neutral spec) and **`83.33%` 3-shot** on `N=216` unseen `RAVDESS` human clips in **`14.41 ms`**.
5. **5/6:** Voice quality fix (`Sprint 16`): `14 ms` WOLA packet crossfading + sub-ms RBJ studio EQ (`-2 dB` @ 3.8 kHz buzz cut) slashes discontinuity jump ratio **`47.3%`** (`14.09 -> 7.43`). Plus hot-swapping **Qwen3-TTS-Base Clone** (`0.0511` WER), **CustomVoice**, and **Kokoro-82M ONNX** (`0.124` RTF, `0 MiB` GPU) mid-call!
6. **6/6:** Everything—bidirectional code (`arcuate/`), claim-audited LaTeX paper (`45/45` checks passing), 5-min quickstart (`docs/PLATO_KEY_QUICKSTART.md`), Voice Studio PWA, & overnight DFlash-2 stress benchmarks—is ready to test locally. Try breaking it and tell us what you build!

---

## 4. Hugging Face Card Template (`README.md` for Artifact Release)

```yaml
---
tags:
  - full-duplex-speech
  - platonic-representation
  - voice-cloning
  - wavlm
  - procrustes
  - woodbury
license: apache-2.0
---
```

- **Included Lightweight Charts (`~85 MB` total, training-free linear operators):**
  - `results/sprint10_13/slot_prefix_chart_35b.pt` (`34 MB`): `Qwen4-35B-A3B` Layer-24 256-PC $\rightarrow$ `Qwen3-TTS` $K=6$ virtual slots
  - `results/sprint14_paper/wavlm_ear_chart_5class.pt` (`4.9 MB`): `WavLM-base-plus` Layer-6 5-class neutral-prior Procrustes chart (`77.31%` ZS / `83.33%` 3-shot on unseen `RAVDESS`)
  - `results/sprint10_13/nullspace_stress_35b.pt` (`2.1 MB`): Lexical-null-space contrastive emphasis operator
  - `results/sprint6_9/ear_to_brain_chart.pt` (`46 MB`): Prosodic 4-class fallback Ear-to-Brain chart

---

## 5. Pre-Publish Verification Checklist

- [x] `CUDA_VISIBLE_DEVICES="" .venv/bin/python paper/audit_claims.py` (`45/45` paper claims matched to `results/` JSONs)
- [x] `CUDA_VISIBLE_DEVICES="" .venv/bin/python paper/validate_latex.py` (`0` LaTeX/BibTeX errors)
- [x] Secret hygiene verified (`.env`, `~/.hermes/.env`, and personal tokens excluded from workspace runner & logs)
- [ ] Compile PDF on machine with TeX Live installed (`cd paper && make`) for arXiv submission bundle
- [ ] Tag release commit & push sanitized charts/scripts + demo WAVs (`results/overnight_demos/live_dflash2/`)
