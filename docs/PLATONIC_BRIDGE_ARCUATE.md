# Project Arcuate — Platonic Latent Bridge & Zero-Gradient Woodbury Speech Imprinting (Proposals 9 & 10)

**Status:** Architecture & Research Extension (Post-Sprint 3)  
**Parent Plan:** [PROJECT_ARCUATE_RESEARCH_PLAN.md](../PROJECT_ARCUATE_RESEARCH_PLAN.md)  
**Living Literature Map:** [LITERATURE.md](../docs/LITERATURE.md)  
**Empirical Baselines:** [SPRINT1_REPORT.md](../results/SPRINT1_REPORT.md) | [SPRINT2_REPORT.md](../results/SPRINT2_REPORT.md) | [SPRINT3_REPORT.md](../results/SPRINT3_REPORT.md)

> [!NOTE]
> Proposals 9 and 10 extend Project Arcuate's Proposals 1–8 (`EIM-GD`, `PSH-Pivot`, `OS-MAPS`, `Mimi-SR32`, `LiveEar-Span`, `PreIgnite-EOT`, `SpanGate-BC`, `IF-Bench`) from **discrete UTF-8 + gradient-based LoRA** coupling to **closed-form geometric latent bridging** (*Plato's Key*, Nov 25, 2026) and **Woodbury null-space weight imprinting** (*Plato's Imprint*, Nov 30, 2026) on our 2×/3× RTX 3090 rig.

---

## 1. Diagnosing the Text Bottleneck & Sprint 1–3 Failures

### 1.1 Information Loss Across the `<oral tone="...">` UTF-8 Bottleneck

In Sprint 1–3, GPU 0 (`Strata :8010`, `Qwen4-35B-A3B`) communicates with GPU 1 (`Qwen3-TTS-1.7B` in `BetaExpressiveBackend`, or `DuetaSpan-7B` in `AlphaDuetaSpanBackend`) exclusively through serialized UTF-8 text wrapped in XML-style attributes inside [strata_client.py](../arcuate/strata_client.py):

```xml
<oral tone="warm" rate="normal">...</oral>
```

Collapsing `Qwen4-35B-A3B`'s rich internal residual trajectory into UTF-8 text plus a 6-way categorical `tone` (`warm`, `empathetic`, `curious`, `surprised`, `serious`, `neutral`) and 3-way `rate` (`slow`, `normal`, `fast`) imposes a **four-way semantic-prosodic bottleneck**:

1. **Contrastive Stress Erasure:** UTF-8 tokens discard focus placement (*"The **updated** balance is $3,842, not $3,100"*). Even when `PSH-Pivot` emits an overt Levelt self-repair marker, the Voice model must guess focal pitch accents from surface punctuation.
2. **Pragmatic Irony & Affective Collapse:** A 6-label `tone` attribute cannot distinguish dry skepticism, gentle reassurance, or reluctant hedging. Worse, once flat UTF-8 text arrives on GPU 1, *Text Dominance* (`arXiv:2610.25599`) suppresses paralinguistic cues 78% of the time, while Moshi-family residual streams collapse high-arousal labels (*happy*, *angry*, *surprise*) onto one shared direction (`arXiv:2610.08887`).
3. **Disambiguated Entity Unbinding:** When `Qwen4` emits rare proper nouns or alphanumeric IDs (`Dr. Maren Kolvik`, `Prof. Fustraik Natrat`, `ZQ-749`, `DF-539`), re-tokenizing UTF-8 strings into `DuetaSpan-7B` or `Qwen3-TTS-1.7B` severs the Brain's latent entity binding. In Sprint 1 (`IF-Bench` 20 cases, [SPRINT1_REPORT.md](../results/SPRINT1_REPORT.md)), Beta still missed at least one target entity in `15 / 20` cases (`Entity-WER = 0.2035`, `0.2333` on `nonce_entities`) and Alpha missed in `20 / 20` (`Entity-WER = 0.3860`, `0.0%` Span-EM).
4. **Uncertainty Calibration Loss:** `Qwen4` knows internally when a retrieved number or tool argument is low-confidence vs. verified. Flattening that distribution into discrete tokens forces either over-confident delivery or brittle text hedges.

### 1.2 Mapping *Plato's Key* and *Plato's Imprint* onto Sprint 2–3 Empirical Findings

Two late-November 2026 breakthroughs explain *why* Arcuate's Sprint 2–3 interventions behaved the way they did—and pinpoint the exact geometric repairs:

| Empirical Observation in Project Arcuate (Sprint 2–3) | Geometric Diagnosis from *Plato's Key* & *Plato's Imprint* | Direct Architectural Implication |
| --- | --- | --- |
| **Single-Point Residual Injection & Last-2-Layer LoRA (`layers[30..31]`):** [os_maps.py](../arcuate/os_maps.py) (`inject_os_maps_span`) and [train_os_maps.py](../arcuate/train/train_os_maps.py) (`forward_os_maps_split`) patched only `transformer.layers[30..31] + depformer + linears` after `out_norm`. | **Single-Layer Patching vs. 20%–80% Depth Trajectories (*Plato's Imprint*, Nov 30, 2026):** Steering across **20%–80% depth trajectories** achieves an **`8×` alignment jump** over single-layer patching. Early layers encode lexical/syntactic surface; the final 20% collapses onto discrete output logits; the middle 20%–80% band (`layers[6..25]` of a 32-layer `DuetaSpan-7B`) is where cross-model conceptual geometry aligns. | Replace terminal `layers[30..31]` patching with multi-layer trajectory projection across 20%–80% depth (`layers[6..25]` in `DuetaSpan-7B`, mid-stack `talker.model.layers` in `Qwen3-TTS-1.7B`). |
| **Position-0 Voice Sink & `TEXT_PAD` Collapse:** PersonaPlex/DuetaSpan pin $t=0$ voice `.pt` embeddings and `440 Hz` carrier frames as permanent attention sinks (`arXiv:2602.06053`, `arXiv:2609.33443`). Sprint 3 Stage B LoRA trained on `TEXT_PAD`-only sequences (`codes[0, :] = 3`). | **Position-0 BOS Attention-Sink Collapse (*Plato's Imprint*, Nov 30, 2026):** Unanchored Position-0 states exhibit extreme spectral collapse (**Participation Ratio `PR = 1.01`**, **`CKA = 0.037`** without BOS/newline), wiping out cross-model alignment. Adding a `"\n"` delimiter prefix or **Spectrally Whitened Procrustes** restores **`CKA = 0.844`**. | Exclude $t=0$ / `TEXT_PAD` sink frames from Procrustes fitting; prepend explicit structural delimiters (`"\n"` / `<sos>`) and apply spectral whitening before orthogonal alignment. |
| **Sprint 3 Stage B Zero-Shot `OS-MAPS` Victory vs. SGD-LoRA Collapse:** On 10 `IF-Bench v1.1` cases ([SPRINT3_REPORT.md](../results/SPRINT3_REPORT.md)), `A1 + OS-MAPS (Zero-Shot)` cut `Entity-WER` from `0.3383` $\rightarrow$ **`0.1050`** (`-0.2333`), jumped `Span-EM` **`+60.0 pp`** (`10.0%` $\rightarrow$ **`70.0%`**), and boosted `Entity Recall` `54.2%` $\rightarrow$ **`86.7%`** (`83.2 ms` TTFA, `0.916` RTF). Conversely, `A1 + OS-MAPS (LoRA) + Mimi-SR32` (`300` SGD steps, `20,185,088` params, loss `5.0730 -> 0.0023`) nearly doubled `F0 IQR` (`15.9` $\rightarrow$ **`27.9 Hz`**) **but** ruined `Entity-WER` (**`0.4367`**, `0.5100` on `numeric_dates`), dropped `Span-EM` back to **`10.0%`**, and inflated `RTF` to `1.716`. | **Unconstrained SGD Forgetting vs. Null-Space Imprinting (*Plato's Key* + *Plato's Imprint*):** Zero-shot `OS-MAPS` succeeded because it injected an additive directional cue while leaving pretrained articulation weights untouched. Conversely, `300`-step SGD LoRA on `TEXT_PAD`-only data had no null-space constraint—pushing `layers[30..31]` and `depformer` weights out of the text-guided entity articulation manifold to minimize acoustic loss. *Plato's Imprint* shows **Sequential Woodbury Null-Space Imprinting** writes new behavior into MLP output projections in **`< 1 ms`/layer** while preserving **`95%–97%`** of unrelated capabilities. | Replace unconstrained 300-step SGD LoRA with closed-form **Woodbury Speech Imprinting** on `layer.gating.linear_out.weight` (`[4096, 11264]`) constrained orthogonal to $N_{\text{bg}}$ conversational & entity-articulation anchors (`lam=10.0`). |

### 1.3 Why Compact Cross-Model Keys Work Across Modalities

*Plato's Key* ([Cheng, Liu, Sul, Baig, Yau & Ré](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), Stanford Hazy Research, Nov 25, 2026) proves that representations across distinct architectures are related by **orthogonal Procrustes rotation plus a single global scalar**, achieving **`74%` concept transfer at `256` principal components (`256`-PC)**, **`99%` multi-hop chaining ($A \to B \to C$)**, **`41%` vs `55%` self-swap** baseline parity, and **`18%` dark memory unlock** of latent knowledge—even when local mutual $k$-NN (`mKNN = 4.5%`) looks deceptively low. Critically, early cross-modal evidence (*Krea-2 12B layer 10* $\rightarrow$ *Qwen3.5 vision layer 6*, **`68%` unseen image match** via a single orthogonal rotation + scale) confirms this shared Platonic geometry extends across modality boundaries, motivating a direct Brain-to-Voice-to-Avatar latent bus in Project Arcuate.

---

## 2. Proposal 9: `Platonic-Key` `512`-Byte Latent Bridge

### 2.1 Mechanism & Mathematical Formulation

**Proposal 9 (`Platonic-Key`)** augments Arcuate's UTF-8 `<oral tone="...">` stream with a **512-byte-per-concept (`256 × bfloat16`) geometric latent sideband** linking GPU 0 (`Strata` / `Qwen4-35B-A3B`) to GPU 1 (`Qwen3-TTS-1.7B` and `DuetaSpan-7B`) and GPU 2 (`Ditto` / `FasterLivePortrait + MuseTalk 1.5` via `ShmAvatarBus v2`).

Let $H_A \in \mathbb{R}^{N \times d_A}$ and $H_B \in \mathbb{R}^{N \times d_B}$ be paired hidden-state matrices collected across $N$ multi-prefix, `"\n"`-delimited prosodic/semantic anchor clauses (excluding Position-0 BOS and `TEXT_PAD` sink tokens) inside the **20%–80% depth trajectory** of Brain model $A$ (`Qwen4-35B-A3B`) and target speech model $B$ (`Qwen3-TTS-1.7B` `talker.model.layers`, $d_B = 2048$; or `DuetaSpan-7B` `transformer.layers`, $d_B = 4096$).

1. **Centering & Top-256 Semi-Orthogonal Basis:**
   Compute column means $\mu_A, \mu_B$ and top-$k$ ($k = 256$) orthonormal right singular subspaces $P_A \in \mathbb{R}^{d_A \times 256}$ ($P_A^\top P_A = I_{256}$) and $P_B \in \mathbb{R}^{d_B \times 256}$ ($P_B^\top P_B = I_{256}$). Optionally apply spectral whitening ($\Sigma^{-1/2}$) per *Plato's Imprint* to prevent sink-mode domination.
2. **Orthogonal Procrustes + Global Scale (`Plato's Key`):**
   Project anchors to 256-D reduced coordinates $\tilde{X} = (H_A - \mu_A) P_A \in \mathbb{R}^{N \times 256}$ and $\tilde{Y} = (H_B - \mu_B) P_B \in \mathbb{R}^{N \times 256}$. Solve:
   $$\min_{R \in O(256),\, \alpha > 0} \| \alpha \tilde{X} R - \tilde{Y} \|_F^2$$
   Via SVD of the cross-covariance $\tilde{X}^\top \tilde{Y} = U \Sigma V^\top$:
   $$R_{A \to B} = U V^\top \in O(256), \qquad \alpha_{A \to B} = \frac{\operatorname{tr}(\Sigma)}{\|\tilde{X}\|_F^2}$$
3. **512-Byte Wire Payload & Target Injection:**
   At inference time on GPU 0, `Strata` extracts the clause-level 20%–80% trajectory vector $h_A \in \mathbb{R}^{d_A}$, projects once via $z_A = \operatorname{bf16}((h_A - \mu_A) P_A) \in \mathbb{BF}16^{256}$ (**exactly `512` bytes**), and streams `platonic_key_bf16` over ZMQ `SpanIPCChannel` / SSE metadata alongside the UTF-8 `<oral>` clause. On GPU 1:
   - **To `Qwen3-TTS-1.7B` (`talker.model.layers`, `d=2048`):** Reconstruct $\Delta h_{\text{Beta}} = \alpha_{A \to \text{Beta}}\, (z_A R_{A \to \text{Beta}}) P_{\text{Beta}}^\top \in \mathbb{R}^{2048}$ and inject across mid-stack `talker.model.layers` (20%–80% depth).
   - **To `DuetaSpan-7B` (`transformer.layers`, `d=4096`):** Reconstruct $\Delta h_{\text{Alpha}} = \alpha_{A \to \text{Alpha}}\, (z_A R_{A \to \text{Alpha}}) P_{\text{Alpha}}^\top \in \mathbb{R}^{4096}$ (either directly from $A$ or chained $A \to \text{Beta} \to \text{Alpha}$ exploiting *Plato's Key*'s `99%` transitive chaining) into `transformer.layers[6..25]` (replacing Sprint 3's terminal post-`out_norm` `inject_os_maps_span` hook).

### 2.2 End-to-End 3-GPU Dataflow Architecture

```mermaid
flowchart LR
    Q["Qwen4-35B-A3B Brain (GPU 0, Strata :8010)"] -->|"Hidden Trajectory (20-80%)"| PK["256-PC Semi-Orthogonal Procrustes (512 B bf16/concept)"]
    Q -->|"UTF-8 <oral> + <preface> SSE"| IPC["ZMQ SpanIPCChannel + SSE Oral/Key Stream"]
    PK -->|"512 B platonic_key_bf16[256]"| IPC
    IPC -->|"R_A->Beta + alpha (d=2048)"| Beta["Qwen3-TTS-1.7B talker.model.layers (GPU 1, d=2048)"]
    IPC -->|"R_A->Alpha + alpha (d=4096)"| Alpha["DuetaSpan-7B transformer.layers[6..25] (GPU 1, d=4096)"]
    Beta -->|"Cross-Model Chain R_Beta->Alpha"| Alpha
    W["Woodbury Speech Imprint (gating.linear_out [4096, 11264], lam=10.0)"] -->|"Null-Space Delta W (<1 ms/layer)"| Alpha
    Beta -->|"80 ms Frame (12.5 Hz)"| Bus["ShmAvatarBus v2 (platonic_key_bf16[256] + kinematic_vec + mimi_codes)"]
    Alpha -->|"80 ms Frame (12.5 Hz)"| Bus
    IPC -->|"512 B Key + DialogueState"| Bus
    Bus -->|"PCM 16k/24k + Affect + 512 B Key"| Avatar["Ditto / MuseTalk 1.5 Avatar (GPU 2, >=25 FPS)"]
```

### 2.3 `ShmAvatarBus v2` Memory Layout Extension (`512`-Byte Slot)

In [shm_bus.py](../arcuate/shm_bus.py), `AvatarConditioningFrame` (`SHM_BUS_VERSION = 1`, `SHM_BUS_MAGIC = 0x4152435541544531`) currently packs per-80 ms frame:
- `pcm_24k_s16` (`int16[1920]`, `3,840 B`) and `pcm_16k_f32` (`float32[1280]`, `5,120 B`),
- `kinematic_affect_vec` (`float32[12]`, `48 B` — gaze yaw/pitch, nod, 6 coarse emotions, blink, arousal),
- `mimi_codes_int16` (`int16[8]`, `16 B`).

Upgrading to **`ShmAvatarBus v2`** (`SHM_BUS_VERSION = 2`, `SHM_BUS_MAGIC = 0x4152435541544532`) appends a single packed field to `AvatarConditioningFrame`:

- `("platonic_key_bf16", ctypes.c_uint16 * 256)` — raw IEEE/Google `bfloat16` bit patterns (`256 × 2 = 512` bytes per 80 ms frame, `6.4 KB/s` at `12.5 Hz`).

This gives future GPU 2 avatar renderers (`Ditto` / `FasterLivePortrait + MuseTalk 1.5`) continuous, sub-categorical micro-expression and gaze-emphasis conditioning directly from the Brain/Voice Platonic manifold without any breaking refactor to `kinematic_affect_vec` or `mimi_codes_int16`.

### 2.4 Proposal 9 Summary Card
- **Hypothesis:** Injecting a `512`-byte `256`-PC Procrustes key across 20%–80% depth trajectories transmits contrastive stress, pragmatic affect, and uncertainty lost by `<oral tone="...">` UTF-8 serialization—lifting `D-LPJ` and `SteerBench` APR without hurting `IF-Bench` entity fidelity.
- **Target Metrics:** `D-LPJ` Contrastive Stress & Emotion+Intonation+Energy (`+18 pp` over `<oral>` text-only `B2-Optimal`), `IF-Bench` `Entity-WER <= 0.08` (`B2-Optimal`) / `<= 0.10` (`Alpha`), zero added TTFA (`< 0.05 ms` projection + ZMQ transfer).
- **Implementation Sketch:** Offline anchor extractor + SVD Procrustes solver (`~100 LOC` pure NumPy/PyTorch, **0 GPU-hours gradient training**), `ShmAvatarBus v2` struct field (`+512 B/frame`), and mid-depth residual hooks in `BetaExpressiveBackend` and `AlphaDuetaSpanBackend`.
- **Novelty Check:** `MoshiRAG` (`arXiv:2604.12928`) trains additive text-encoder fusion over 474k dialogues; `SteerablePlex` (`arXiv:2610.12201`) uses text-only RL-steered prompts; `OS-MAPS` (Proposal 3) uses discrete 6-key audio prototypes. **Our delta:** First training-free `512`-byte semi-orthogonal Procrustes Brain-to-Voice-to-Avatar latent bridge.

---

## 3. Proposal 10: `Woodbury Speech Imprint` — Zero-SGD Prosody & Entity Consolidation

### 3.1 Fixing Sprint 3 LoRA Overfitting via Closed-Form Null-Space Projection

In Sprint 3 Stage B ([SPRINT3_REPORT.md](../results/SPRINT3_REPORT.md)), `300`-step SGD LoRA on `DuetaSpan-7B` expanded `F0 IQR` (`15.9` $\rightarrow$ `27.9 Hz`, `31.1 Hz` on `numeric_dates`) **but** degraded `Entity-WER` from `0.3383` (`A1`) and `0.1050` (`A1 + OS-MAPS Zero-Shot`) to **`0.4367`**. Two root causes interacted: (1) training `20.19M` unconstrained LoRA parameters on `TEXT_PAD`-only (`codes[0, :] = 3`) frames shifted weights out of the text-articulation subspace, and (2) targeting only `layers[30..31]` forced prosodic adaptation onto the fragile output readout layers.

**Proposal 10 (`Woodbury Speech Imprint`)** replaces gradient descent with **closed-form Sequential Woodbury Null-Space Imprinting** (*Plato's Imprint*, Nov 30, 2026) applied to `DuetaSpan-7B`'s MLP output projections `layer.gating.linear_out.weight` across the 20%–80% depth band (`transformer.layers[6..25]`).

### 3.2 Exact Equations & Tensor Dimensions

In `DuetaSpan-7B`, each transformer layer's gating MLP output linear weight has shape:
$$W_0 = \texttt{layer.gating.linear\_out.weight} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}} = \mathbb{R}^{4096 \times 11264}$$
under PyTorch's row-vector linear convention $y = x W^\top$ for intermediate gating activations $x \in \mathbb{R}^{1 \times 11264}$.

Let:
- $K_{\text{bg}} \in \mathbb{R}^{N_{\text{bg}} \times 11264}$ be intermediate gating activations harvested from **$N_{\text{bg}}$ diverse conversational & entity-rich speech anchors** (explicitly containing spoken digits, dates, nonce names, `"\n"`/`<sos>` prefixes, and active text stream tokens—*never* `TEXT_PAD`-only).
- $K_{\text{imp}} \in \mathbb{R}^{N_{\text{imp}} \times 11264}$ ($N_{\text{imp}} \ll 11264$, e.g., $N_{\text{imp}} = 8$–$64$ key frames) be gating activations for target expressive spans (e.g., `OS-MAPS` `Expresso` prototypes + `Platonic-Key`-aligned trajectories).
- $R_{\text{imp}} = Y_{\text{target}} - K_{\text{imp}} W_0^\top \in \mathbb{R}^{N_{\text{imp}} \times 4096}$ be the desired residual-stream shift in the 20%–80% depth trajectory, where $Y_{\text{target}} - K_{\text{imp}} W_0^\top$ encodes the prosodic dynamic-range delta (`Mimi-SR32` / `OS-MAPS` target).
- $\lambda = 10.0$ be the Tikhonov ridge regularization weight.

We seek the minimum-norm perturbation $\Delta W \in \mathbb{R}^{4096 \times 11264}$ that realizes $R_{\text{imp}}$ on the imprint spans while minimizing output drift $K_{\text{bg}} \Delta W^\top$ on all $N_{\text{bg}}$ background conversational & entity anchors:
$$\min_{\Delta W \in \mathbb{R}^{4096 \times 11264}} \frac{1}{2} \| K_{\text{imp}} \Delta W^\top - R_{\text{imp}} \|_F^2 + \frac{1}{2} \| K_{\text{bg}} \Delta W^\top \|_F^2 + \frac{\lambda}{2} \|\Delta W\|_F^2$$

Defining the regularized background precision inverse $P_\lambda \in \mathbb{R}^{11264 \times 11264}$:
$$P_\lambda = \left(K_{\text{bg}}^\top K_{\text{bg}} + \lambda I_{11264}\right)^{-1}$$
When $N_{\text{bg}} < 11264$ (or for factored low-memory storage on GPU 1), the **Woodbury matrix identity** computes $P_\lambda$ via an $N_{\text{bg}} \times N_{\text{bg}}$ solve instead of an $11264 \times 11264$ inversion:
$$P_\lambda = \frac{1}{\lambda} I_{11264} - \frac{1}{\lambda} K_{\text{bg}}^\top \left(\lambda I_{N_{\text{bg}}} + K_{\text{bg}} K_{\text{bg}}^\top\right)^{-1} K_{\text{bg}}$$

Applying the **Woodbury push-through identity** to $(P_\lambda^{-1} + K_{\text{imp}}^\top K_{\text{imp}})^{-1} K_{\text{imp}}^\top$ gives the exact closed-form update in **`< 1 ms`/layer**:

1. **Null-space projection of imprint keys** ($U \in \mathbb{R}^{N_{\text{imp}} \times 11264}$):
   $$U = K_{\text{imp}} P_\lambda$$
   *(Using the factored form avoids ever materializing $11264 \times 11264$ dense matrices on GPU 1: $U = \frac{1}{\lambda} K_{\text{imp}} - \frac{1}{\lambda} (K_{\text{imp}} K_{\text{bg}}^\top) (\lambda I_{N_{\text{bg}}} + K_{\text{bg}} K_{\text{bg}}^\top)^{-1} K_{\text{bg}}$, taking only `11.5 MB`/layer for $N_{\text{bg}}=512$ in `bfloat16`!)*
2. **Tiny Gram solve** ($S \in \mathbb{R}^{N_{\text{imp}} \times N_{\text{imp}}}$):
   $$S = I_{N_{\text{imp}}} + U K_{\text{imp}}^\top$$
3. **Closed-form weight update** ($\Delta W \in \mathbb{R}^{4096 \times 11264}$):
   $$\Delta W = \left(S^{-1} R_{\text{imp}}\right)^\top U, \qquad W_{\text{new}} = W_0 + \Delta W$$
4. **Optional sequential consolidation** (for incremental batches without re-accumulating $K_{\text{bg}}$):
   $$P_\lambda^{\text{next}} = P_\lambda - U^\top S^{-1} U$$

### 3.3 Why This Fixes Sprint 3 Stage B Immediately
- **Zero Gradient Forgetting:** By projecting $K_{\text{imp}}$ through $P_\lambda$, any update direction aligned with high-variance entity/conversational anchors in $K_{\text{bg}}$ is damped proportionally to its anchor covariance, preserving `95%–97%` of unrelated capabilities (*Plato's Imprint*)—directly preventing Sprint 3's `0.1050 -> 0.4367` `Entity-WER` regression.
- **No Optimizer VRAM Spike:** `DuetaSpan-7B` uses `18,807 MiB` in inference (`SPRINT3_REPORT.md` Stage B). SGD LoRA required splitting `layers[0..29]` vs `layers[30..31]` and gradient checkpointing just to stay under `18.5 GiB` (`18.165 GiB` peak). Woodbury imprinting computes $K_{\text{bg}}$ and $K_{\text{imp}}$ in pure `torch.no_grad()` forward passes and updates `gating.linear_out.weight` layer-by-layer in `< 1 ms`/layer (`~20 ms` total across `layers[6..25]`), staying strictly inside GPU 1's `24 GB` ceiling with zero Adam states.

### 3.4 Proposal 10 Summary Card
- **Target Metrics:** Preserve `A1 + OS-MAPS` entity fidelity (`Entity-WER <= 0.10`, `Span-EM >= 70%`) while recovering `F0 IQR >= 26 Hz` (`Mimi-SR32`-compatible warmth) and holding `RTF <= 0.95` (eliminating LoRA's `1.716` RTF regression).
- **Implementation Sketch:** `arcuate/train/woodbury_imprint.py` (~180 LOC): collect $N_{\text{bg}} = 512$ conversational + `IF-Bench`-style anchor keys per layer (`no_grad`), solve factored Woodbury push-through (`lam=10.0`) onto `transformer.layers[6..25].gating.linear_out.weight` (`[4096, 11264]`), and evaluate in the existing 3-arm Sprint 3 Stage B harness.

---

## 4. Honest Boundaries & Publishable Paper Plan

### 4.1 Honest Technical Boundaries

1. **Single-Token vs. Multi-Token Discourse Trajectories:** *Plato's Key* evaluates single-token/single-concept static projections (`256`-PC Procrustes). Spoken prosody—contrastive stress shifts, clause-final intonation, and Levelt self-repair pivots—unfolds over **multi-token sequences**. Proposal 9 therefore transmits one `512`-byte key *per oral clause / semantic focus span* (or 12.5 Hz frame-interpolated keyframes), rather than expecting one turn-initial vector to govern an entire 15-second reply.
2. **Paraphrase Invariance via Multi-Prefix Averaging:** Raw LLM hidden states vary under prompt wording and Position-0 sink contamination (`PR = 1.01`, `CKA = 0.037`). Extracting reliable `Qwen4-35B-A3B` concept keys requires **multi-prefix averaging** across $M$ paraphrased oral templates with explicit `"\n"` / `<oral>` delimiters and spectral whitening before SVD Procrustes fitting.
3. **Cross-Modal Prosody Anchoring Gap:** While *Krea-2* $\rightarrow$ *Qwen3.5* (`68%` unseen image match) proves orthogonal alignment across text-image spaces, aligning a **MoE text Brain (`Qwen4-35B-A3B`)** to a **discrete acoustic-codec Speech LM (`DuetaSpan-7B` / `Qwen3-TTS-1.7B`)** crosses a wider representational boundary. Purely unsupervised text-only anchors cannot specify pitch/timbre axes; `P_A, P_B, R` must be calibrated over **paired `(oral_text, expressive_audio)` concept banks** (e.g., `Expresso` + `OS-MAPS` prototypes).
4. **Factored Memory Budget on 24 GB RTX 3090:** Materializing dense `[11264, 11264]` FP32 precision matrices across 20 layers (`layers[6..25]`) would consume `~10.15 GB` VRAM. Storing factored `bfloat16` anchors `K_bg` (`[512, 11264]` = `11.5 MB`/layer, `~230 MB` total) and streaming layer-by-layer keeps GPU 1 well below `20 GB` alongside `DuetaSpan-7B`.

### 4.2 Target Paper Blueprint

- **Working Title:** *"Cross-Modal Plato's Key & Null-Space Imprinting for Real-Time Speech Synthesis"*
- **Target Venues:** Interspeech / EMNLP / ICLR / NeurIPS (Audio & Systems Track)
- **Core Contributions:**
  1. **Diagnosing the Brain-to-Voice Bottleneck:** Empirical proof across `IF-Bench` Sprints 1–3 that UTF-8 `<oral>` serialization drops pragmatic/contrastive prosody and entity binding, while unconstrained SGD LoRA (`20.19M` params) induces severe `Entity-WER` forgetting (`0.1050` $\rightarrow$ `0.4367`).
  2. **`Platonic-Key` (`512`-Byte Cross-Model Bridge):** Training-free `256`-PC semi-orthogonal Procrustes + global scale projection across 20%–80% depth trajectories (`Qwen4-35B-A3B` $\rightarrow$ `Qwen3-TTS-1.7B` / `DuetaSpan-7B` / `ShmAvatarBus v2`), with `"\n"` + spectral whitening against Position-0 sink collapse.
  3. **`Woodbury Speech Imprint`:** Closed-form `< 1 ms`/layer null-space projection on `gating.linear_out.weight` (`[4096, 11264]`, `lam=10.0`) against $N_{\text{bg}}$ conversational & entity anchors—recovering `F0 IQR` dynamic range without SGD forgetting.
- **Planned Controlled Ablation Table:**
  - Baselines: `Context Spanning` (`arXiv:2609.33443`), `Beta B2-Optimal`, `Alpha A1` (clean), `Alpha A1 + OS-MAPS Zero-Shot`, `Alpha A1 + OS-MAPS SGD-LoRA (Sprint 3)`.
  - Proposed Arms: `+ Platonic-Key (single-layer vs. 20–80% trajectory)`, `+ Whitened / "\n"-anchored Procrustes`, `+ Woodbury Speech Imprint (lam sweep)`, evaluated on `IF-Bench v1.1`, `FDB-v3`, `SteerBench`, and `Live-ProsodyJudge (D-LPJ)`.
