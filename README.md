# Project Arcuate & Plato's Key (`6up Labs`)

**Sub-millisecond 512-byte Platonic Key bridges for high-fidelity, full-duplex local voice + frontier reasoning LLMs on consumer GPUs.**

> **Research credit** — Arcuate builds on [*Plato's Key: The Shared Geometry of Language Models*](https://arxiv.org/abs/2612.33762) by **Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, and Christopher Ré** (2026).
>
> The authors used orthogonal Procrustes alignment and a single scale factor to map hidden states between frozen language models. Arcuate adapts that approach to speech by [packing 256 components into a 512-byte key](docs/PLATO_KEY_QUICKSTART.md) for its voice pipeline.
>
> [Stanford Hazy Research article](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Authors’ code](https://github.com/HazyResearch/platos-key)

- **GPU 0 (`Strata :8010` + `DFlash-2`):** Frozen `Qwen4-35B-A3B` reasoning brain (`140.4 tok/s` fast / `174.9 tok/s` `<think>`) publishing `256`-PC `bfloat16` (`512` B + CRC-32) Layer-24 hidden keys directly from its CUDA decode graph into `/dev/shm` at **`4.12 us`** RTT (`+0 MiB` GPU 0 VRAM overhead).
- **GPU 1 (`Arcuate :8020`):** Causal packet streaming `Qwen3-TTS-1.7B-Base` / `CustomVoice` (`14 ms` WOLA + RBJ Studio DSP), `Whisper large-v3-turbo` rolling ASR, `WavLM-base-plus` 5-class neutral-prior Ear-to-Brain + Target-Speaker Lock, and zero-VRAM CPU `Kokoro-82M ONNX` (`0.124` shootout RTF).

---

## Research Paper & Figures

Read the full story—covering all five instructive negative results, geometric formulations, out-of-sample controls, and live dual-GPU benchmarks:

- **Shareable Markdown Paper:** [paper/PUBLIC_PAPER.md](paper/PUBLIC_PAPER.md) (`45/45` claims audited against raw JSON artifacts in `results/`)
- **Self-Contained HTML Paper (offline + print-to-PDF ready):** [paper/PUBLIC_PAPER.html](paper/PUBLIC_PAPER.html)
- **Camera-Ready LaTeX Source:** [paper/main.tex](paper/main.tex), [paper/references.bib](paper/references.bib), and [paper/figures/](paper/figures/)

---

## Verified Highlights (Sprints 1–20)

| Benchmark / Capability | Baseline / Control | **Project Arcuate (Ours)** | Evidence |
| --- | --- | --- | --- |
| **Voice Streaming TTFA (`B2-Optimal`)** | `2,060.7 ms` (`B0` blocking) | **`57.2 ms` p50** (`0.438` RTF, `0.1400` WER) | [b2_optimal_ifbench25.json](results/sprint3/b2_optimal_ifbench25.json) |
| **Woodbury 5-Layer Sleep Imprint** | `0.4367` Entity-WER (`SGD LoRA`) | **`0.2133` WER** (`488.2 ms` fit, `99.9992%` retention) | [PROJECT_STATS.md](PROJECT_STATS.md) |
| **Live `Strata` CUDA Graph Tap** | Text-only serialization | **`4.12 us`** RTT (`160/160` CRC-32, `+0 MiB` GPU 0) | [sprint10_metrics.json](results/sprint10_13/sprint10_metrics.json) |
| **5-Class Real Human `WavLM` Ear (`RAVDESS`)** | `25.0–29.2%` Whisper unseen | **`77.31%`** ZS / **`83.33%`** 3-shot (`95.8–100%` neutral) | [wavlm_ear_metrics.json](results/sprint14_paper/wavlm_ear_metrics.json) |
| **Studio WOLA + DSP (`CustomVoice`)** | `14.09` jump ratio | **`7.43`** (`-47.3%` clicks), `-23%` buzz, `68.0 Hz` F0 IQR | [sprint16_voice_shootout.json](results/overnight_s15_20/sprint16_voice_shootout.json) |
| **On-Demand `Qwen3-Base` Clone (`x_vector`)** | `1.2277` multi-ref ICL WER | **`0.0511` WER** (`-95.8%`, `88.51 ms` TTFA) | [sprint16_voice_shootout.json](results/overnight_s15_20/sprint16_voice_shootout.json) |
| **Live Dual-GPU `DFlash-2` E2E Duet** | Uncalibrated / blocking stall | **`0.24 ms`** deep floor, **`0.1553 ms`** barge flush (`9/9`) | [duet_stress_report.json](results/overnight_s15_20/duet_stress_report.json) |

---

## Verify Paper & Tests (Any Machine, CPU-Only Included)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Verify all 45 paper claims against tracked benchmark JSONs & validate LaTeX
CUDA_VISIBLE_DEVICES="" python paper/audit_claims.py
CUDA_VISIBLE_DEVICES="" python paper/validate_latex.py

# Run CPU unit & integration test suite
CUDA_VISIBLE_DEVICES="" pytest tests/ -q
```

## Live Dual-GPU Hardware Setup & Optional Checkpoints

```bash
# Install PyTorch + Transformers + Whisper (and optional Kokoro ONNX)
pip install -e ".[torch,onnx]"

# Start GPU-1 Voice Studio + Platonic Bridge against local Strata/OpenAI-compatible :8010
bash scripts/run_live_voice.sh --host 0.0.0.0 --port 8020 --strata-url http://127.0.0.1:8010

# (Optional) Expose self-signed HTTPS on :8443 for mobile iOS/Android LAN browsers
bash scripts/run_mobile_https.sh
```

> **Note on Large Pre-Fitted Charts (`~85 MB`):** Lightweight benchmark JSON artifacts are included directly under `results/` so `paper/audit_claims.py` (`45/45`) and the mock/CPU test suite run immediately on clone. Optional pre-fitted `.pt` Procrustes charts (`slot_prefix_chart_35b.pt`, `wavlm_ear_chart_5class.pt`, `nullspace_stress_35b.pt`, `ear_to_brain_chart.pt`) are excluded from Git (>10–200 MB binaries) and can be hosted via GitHub Releases / Hugging Face or regenerated from the scripts in `arcuate/platonic/`.

- **Paper Claim Audit & Validation:** [paper/audit_claims.py](paper/audit_claims.py), [paper/validate_latex.py](paper/validate_latex.py)
- **Developer Quickstart & Launch Kit:** [docs/PLATO_KEY_QUICKSTART.md](docs/PLATO_KEY_QUICKSTART.md), [docs/LAUNCH_KIT_PLATOS_KEY.md](docs/LAUNCH_KIT_PLATOS_KEY.md)
- **Full Benchmark Ledger:** [PROJECT_STATS.md](PROJECT_STATS.md)
