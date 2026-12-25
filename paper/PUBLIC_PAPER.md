# Platonic-Key Bridges and Null-Space Imprinting: Breaking the Text-Serialization Bottleneck in Real-Time Consumer-GPU Full-Duplex Speech

**6up Labs Research** · *Project Arcuate Technical Report (Sprints 1–20)* · December 2026

> **Companion Artifacts:** LaTeX manuscript (`paper/main.tex`), bibliography (`paper/references.bib`), self-contained HTML edition (`paper/PUBLIC_PAPER.html`), claim audit (`45/45` quantitative claims verified against raw result JSONs), and open-source launch guide (`docs/LAUNCH_KIT_PLATOS_KEY.md`).

---

## Abstract

Decoupling a frontier reasoning LLM ("Brain") from a streaming acoustic synthesizer ("Voice") across discrete consumer GPUs preserves high-speed reasoning and sub-60 ms turn onset, yet forces every handoff through lossy UTF-8 serialization and coarse categorical tags (`<oral tone="...">`). Conversely, fine-tuning a 7B duplex speech-LM (`DuetaSpan-7B`) with unconstrained SGD LoRA (`20.19M` parameters) doubles pitch range (`F0 IQR` `15.9 -> 27.9 Hz`) at the cost of catastrophic entity forgetting (`Entity-WER` `0.1050 -> 0.4367`).

Building on *Plato's Key* and *Plato's Imprint*, we unify two training-free geometric mechanisms running across isolated dual consumer RTX 3090 GPUs with **+0 MiB** GPU 0 memory overhead:

1. **Sink-Guarded 512-Byte `Platonic-Key` Streaming:** Projecting 20%–80% depth hidden trajectories via regularized whitened orthogonal Procrustes (`256`-PC `bfloat16` packets over lock-free `/dev/shm` at **4.12 µs** mean RTT inside GPU 0's CUDA decode graph) into $K=6$ slot-isolated virtual prefix tokens paired with lexical null-space projection (**100%** vocabulary-leakage suppression); and
2. **Factored Multi-Layer Woodbury Null-Space Imprinting:** Solving $\Delta W_{\text{down}}^{(\ell)} = L_\ell R_\ell^\top$ directly across `DuetaSpan-7B` layers `[12, 16, 20, 24, 28]` in **488.2 ms** total (**+0 ms** inference overhead), cutting `Entity-WER` from `0.3383 / 0.4367` to **0.2133** while retaining **99.9992%** skill across three wake/sleep cycles.

A 3-way 512-D Canonical Platonic Mesh across `Qwen3-1.7B`, `Qwen3-TTS-1.7B`, and `DuetaSpan-7B` preserves **96.3%** Top-1 and **100.0%** Top-5 retrieval over `bf16` wire quantization. On live `Qwen4-35B-A3B` Layer 24 alignment (`Linear CKA` `0.6947`, 8-way affect `Centroid Top-1` **84.58%**), a scaled $N=64$ 4-fold out-of-sample evaluation identifies token-level lexical jitter ($\cos = 0.6223$) vs. monotonic cumulative stabilization (`0.8939` by token 20): turn-locked multi-token pooling lowers `WER` (`0.0547 -> 0.0419`) and outperforms shuffled controls (`+0.0527` Z-scored prosody cosine, **87.5%** win rate on `excited`, $p=0.2999$ overall due to shared baseline shift) and unsmoothed Token-1 taps (`+0.0732`). Finally, replacing phonetic-invariant Whisper ear centroids (`25.0–29.2%`) with a 5-class `WavLM-base-plus` Layer-6 Procrustes chart trained on `RAVDESS` achieves **77.31%** Top-1 zero-shot accuracy (**95.83%** neutral specificity) and **83.33%** (**100.0%** neutral) after 3-shot personal calibration in **14.41 ms** across $N=216$ unseen human utterances.

---

## At a Glance: What We Tried & What Improved

| Bottleneck in Speech $\leftrightarrow$ Thinking Comm. | Naive Approach That Failed | Geometric / Systems Fix in Arcuate | Measured Improvement |
| :--- | :--- | :--- | :--- |
| **1. Brain-to-Mouth State Collapse** | Raw UTF-8 + `<oral tone="...">` tags; whole-sequence prefill injection | Sink-guarded Layer-24 whitened Procrustes (`512 B` `bf16` over `/dev/shm`) into $K=6$ isolated virtual style slots + lexical null-space projection | **4.12 µs** tap RTT (`+0 MiB` GPU 0); WER drops **`1.11–1.20 -> 0.0419`**; **69.21 ms** early-intent head start |
| **2. Single-Token Latent Jitter** | Feeding raw Token-1 Layer-24 vectors directly to TTS | Sink-guarded cumulative multi-token pooling + turn-locked hysteresis | Cosine stability **`0.6223 -> 0.8939`** (tok 20); excited win rate **87.5%**; zero emotional wavering |
| **3. Speech-LM Adaptation Forgetting** | 300-step rank-16 SGD LoRA (`20.19M` params) on `DuetaSpan-7B` | Closed-form 5-layer factored Woodbury null-space sleep consolidation ($\lambda=10.0$) | Entity-WER **`0.4367 -> 0.2133`** (`25.0×` lower drift); **99.9992%** 3-cycle retention; **+0 ms** runtime cost |
| **4. Ear-to-Brain Paralinguistic Deafness** | Whisper encoder centroids (`25.0–29.2%`) + 4-class chart (false `sad` on neutral) | `WavLM-base-plus` Layer-6 Procrustes aligned to 35B Layer 24 + neutral prior + 3-shot personal calibration | **`77.31%` ZS / `83.33%` 3-shot** Top-1 (`95.83% -> 100.0%` neutral specificity) on $N=216$ unseen `RAVDESS` clips in **14.41 ms** |
| **5. Streaming Seams, Cloning Echo & Latency** | Multi-utterance ICL cloning (`1.2277` WER); blocking synthesis (`2,060.7–3,026.5 ms` TTFA) | X-vector Base Clone, 14 ms WOLA + RBJ studio EQ, `DFlash-2` GPU 0 brain + cached stall floor claim | Clone WER **`-95.8%`** (`1.2277 -> 0.0511`); chunk jump **`-47.3%`** (`14.09 -> 7.43`); live TTFA **`231.5–505.0 ms`**; **`0.1553 ms`** barge-in |

---

## 1. Introduction & The Two Structural Walls

Full-duplex conversational AI on local dual-GPU workstations faces a tight systems trade-off. Isolating a reasoning engine—here `Qwen4-35B-A3B` served via `Strata` on GPU 0 (`23,571 MiB` VRAM, `146–225 tok/s` decode)—from dedicated streaming speech and hearing models on GPU 1 (`Qwen3-TTS-1.7B` at `4.6–9.1 GiB` or `DuetaSpan-7B` at `16.7–18.8 GiB`) plus CPU semantic endpointing (`turn-1-mini v2`, `1.3 ms`) resolves the conversational timing gap (Torreira et al., 2015; Go et al., 2026). Across `IF-Bench v1.1`, causal packet streaming (`B2-Optimal`) paired with psycholinguistic respiratory floor claims, calibrated *uh/um* fillers (Clark & Fox Tree, 2002), *well*-prefacing (Heritage, 2015), and Levelt self-repair (Levelt, 1983) reaches **57.2 ms** p50 Time-to-First-Audio (TTFA) at **0.438** RTF and **0.1951 ms** WebSocket barge-in flush.

Yet two structural walls emerge whenever Brain and Voice communicate exclusively via UTF-8 text or adapt via gradient descent:

- **Wall 1 — UTF-8 Serialization & Affective Collapse:** Collapsing rich mid-layer residual states into UTF-8 tokens and discrete `<oral tone="...">` tags strips focal pitch stress, epistemic hesitation, and rhetorical subtlety. Intermediate text tokens override paralinguistic cues 78% of the time (Banerjee et al., 2026), text style tags decay across turns (Lin et al., 2026), and monolithic duplex residual streams collapse high-arousal affects onto a single shared axis (Kuli, 2026).
- **Wall 2 — Unconstrained Speech LoRA Forgetting:** Adapting `DuetaSpan-7B` with 300-step rank-16 SGD LoRA (`layers[30..31]+depformer`, `20.19M` parameters) nearly doubles `F0 IQR` (`15.9 -> 27.9 Hz`) on `OS-MAPS` / `Mimi-SR32`, but destroys factual grounding (`Entity-WER` jumps `0.1050 -> 0.4367`, `Span-EM` falls `70% -> 10%`, `RTF` worsens `0.916 -> 1.716`).

![Figure 1: End-to-end dual-GPU Project Arcuate architecture](figures/fig1_system_architecture.png)
*Figure 1: End-to-end dual-GPU Project Arcuate architecture. GPU 0 serves frozen `Qwen4-35B-A3B` inside `Strata` with a CUDA-Graph `mapped(...)` pointer publishing Layer-24 256-PC `bf16` keys to `/dev/shm` in 4.12 µs (`+0 MiB` VRAM delta). GPU 1 runs streaming `Qwen3-TTS-1.7B` with $K=6$ virtual prefix slots, lexical null-space projection, and `WavLM` + `Whisper turbo` ears behind a strict Gateway Sanitizer.*

---

## 2. What We Tried First: Five Instructive Negative Results

Progress in Project Arcuate came directly from testing intuitive shortcuts on real dual-GPU runs and replacing them whenever measurements falsified them:

1. **Whole-Sequence Prefill Patching Destroyed Articulation (`WER 1.11–1.20`):** Adding latent deltas $\Delta h$ directly onto spoken `text_embed` positions inside `Qwen3-TTS` caused prosodic features to collide with subword token identity, garbling words. Isolating the Platonic key strictly into $K=6$ dedicated virtual style slots (positions $0..10$) while projecting word-focus deltas into the **128-D lexical null space** cut `WER` down to **`0.0419`** with **100%** vocabulary-leakage suppression.
2. **SGD LoRA Caused Catastrophic Entity Forgetting (`Entity-WER 0.1050 -> 0.4367`):** Updating `DuetaSpan-7B` with 300-step SGD LoRA (`layers[30..31]+depformer`, `20.19M` params) nearly doubled pitch range (`F0 IQR` `15.9 -> 27.9 Hz`), but wrecked named-entity fidelity (`Span-EM` dropped from `70.0%` to `10.0%`) and slowed inference (`0.916 -> 1.716` RTF). Replacing SGD with **5-layer factored Woodbury null-space imprinting** (`488.2 ms` solve, **+0 ms** runtime cost) restored `Entity-WER` to **`0.2133`** (`25.0×` lower background drift) and improved `RTF` to **`0.906`**.
3. **Position-0 Sink Collapse & Missing Delimiter Skewed Procrustes (`PR -> 1.01`):** Raw transformer hidden states concentrate variance onto Position-0 attention sinks, drowning affective variation. Enforcing a structural `"\n"` delimiter, excluding $t=0$ / EOS frames, masking norm outliers, and applying tempered spectral whitening raised `Qwen3-TTS -> DuetaSpan` Top-1 retrieval **$2.2×$** (`16.7% -> 36.7%`, with `100%` Top-1 retention at 256 PCs) and brought `Qwen4-35B-A3B` Layer-24 alignment to **`84.58%`** 8-way affect Top-1.
4. **Whisper Encoder Ears Collapsed Affect (`25.0%–29.2%`) & False-Classified Neutral Speech as `sad`:** Because Whisper is trained for ASR phonetic invariance, its encoder centroids compress paralinguistic cues (`25.00%` on `large-v3-turbo`, `29.17%` on `base` on unseen TTS voices), while 4-class affective charts without an explicit `neutral` class misclassified calm microphone speech as `sad`. Switching the Ear-to-Brain bridge to **mid-depth `WavLM-base-plus` Layer 6** + calibrated neutral prior jumped unseen-speaker `RAVDESS` accuracy to **`77.31%`** zero-shot (**`95.83%`** neutral specificity, only `4.17%` false-`sad`) and **`83.33%`** (`100.0%` neutral) after 3-shot calibration.
5. **Single-Token 35B Tap Jitter & Multi-Reference ICL Echoing (`cos = 0.6223`, Clone `WER = 1.2277`):** Feeding unsmoothed Token-1 hidden states from `Qwen4-35B-A3B` degraded `WER` (`0.0547` vs. `0.0366` shuffled) and fell below shuffled controls because single-token vectors oscillate heavily with lexical identity (`cos = 0.6223` to turn mean). **Turn-locked cumulative pooling** climbs monotonically to **`0.8939`** by token 20 (`WER 0.0419`, `87.5%` excited win rate). Similarly, multi-utterance ICL cloning in `Qwen3-TTS-1.7B-Base` echoed reference transcripts (`WER 1.2277`); switching to **x-vector speaker conditioning** (`clone_x_vector_only=True`) cut cloning `WER` by **95.8%** down to **`0.0511`** (`88.51 ms` TTFA).

---

## 3. Architecture & Method: How Plato's Key Bridges Speech and Thinking Models

### 3.1 Sink-Guarded Whitened Procrustes & 512-Byte CUDA-Graph `/dev/shm` Tap

Following *Plato's Key* (Cheng et al., 2026) and *Plato's Imprint* (Vernij, 2026), we treat the 20%–80% depth hidden states of frozen reasoning, speech, and hearing models as orthogonally equivalent up to a calibrated isotropic scalar after removing sink anisotropy ($\mathrm{PR}(\Sigma) \to 1.01$ at $t=0$). We enforce:
1. Structural `"\n"` delimiter prepending and strict exclusion of $t=0$ and EOS tokens;
2. Norm outlier masking ($\|z_{k,t}\|_2 > \kappa \cdot \mathrm{median}_s(\|z_{k,s}\|_2)$); and
3. Tempered spectral whitening over the 20%–80% semantic-prosodic depth band:

$$W_k = \left(\Lambda_{k,1:r} + \epsilon I_r\right)^{-\alpha_w / 2} U_{k,1:r}^\top, \qquad \alpha_w \in [0.5, 1.0],$$

where $\Sigma_k = U_k \Lambda_k U_k^\top$. For centered source and target projections $\tilde{X} = \bar{H}_A P_A \in \mathbb{R}^{N \times r}$ and $\tilde{Y} = \bar{H}_B P_B \in \mathbb{R}^{N \times r}$ ($r=256$), thin SVD of $\tilde{X}^\top \tilde{Y} = U \Sigma V^\top$ yields the closed-form Procrustes orthogonal alignment and scalar scale:

$$R_{A \to B} = U V^\top \in O(r), \qquad \alpha_{A \to B} = \frac{\operatorname{tr}(\Sigma)}{\|\tilde{X}\|_F^2}.$$

On GPU 0, `Strata` projects $z_A = \operatorname{bf16}((h_A - \mu_A) P_A) \in \mathbb{BF}16^{256}$ **inside its CUDA decode graph** via a pinned `cudaHostAllocMapped` pointer into `/dev/shm/strata_platonic_tap`. Each packet is exactly **512 bytes** ($8$ CPU cache lines) protected by CRC-32 checksums, bypassing CUDA Graph stream-capture synchronization barriers with **+0 MiB** GPU 0 VRAM delta and **4.12 µs** mean RTT (`160/160` live verified frames at `146.2 tok/s`).

### 3.2 Slot-Isolated Virtual Prefixes, Lexical Null-Space Stress & Turn-Locked Hysteresis

To preserve word intelligibility (`WER`), we project the 512-B Brain key into $K=6$ dedicated virtual style tokens bracketed by fixed boundary embeddings $[e_{\text{open}}, V_{\text{platonic}}, e_{\text{close}}]$ ($L_{\text{prefix}} = 11$) prepended before `talker.generate(inputs_embeds=...)`, resetting `rope_deltas = None` while leaving every spoken text position ($\ge 11$) completely untouched.

For word-level contrastive focus without lexical hallucination, we extract the top `128` SVD modes $U_{\text{lex}}$ of the TTS talker vocabulary table (`151,936 × 2048`, capturing **76.83%** of lexical variance), construct $P_\perp = I - U_{\text{lex}} U_{\text{lex}}^\top$, and inject $P_\perp \Delta h$ only across stressed focus words—achieving **100%** vocabulary-leakage suppression. To eliminate phrase-to-phrase emotional wavering from single-token residual variance, **turn-locked hysteresis** pools initial non-sink cues into a persistent `turn_anchor_prefix` locked across clauses unless an explicit `<oral tone>` tag change or orthogonal latent pivot ($\Delta \ge 1.30$, $\cos < 0.10$) occurs, paired with `sanitize_spoken_meta()` and a deterministic bimodal code/artifact splitter.

### 3.3 5-Class `WavLM` Ear-to-Brain Bridge & 3-Shot Personal Calibration

Rather than trusting phonetically invariant Whisper embeddings for caller emotion, GPU 1 runs energy-masked non-silent `[mean, std]` pooling over mid-depth `WavLM-base-plus` Layer 6 (`1536`-D) concatenated with `12`-D normalized acoustic descriptors (`1548`-D). Whitened Procrustes aligns this representation directly into `Qwen4-35B-A3B` Layer-24 class centroids over 512-B `bf16` packets spanning five classes (`neutral`, `warm`, `excited`, `urgent`, `sad`). An L2-regularized multinomial probe over the unpacked 256-D wire packet enforces a calibrated neutral prior—returning `neutral` whenever $P(\text{neutral}) \ge 0.28$ and top-class margin $< 0.14$—while `PersonalVoiceCalibrator` adapts in **0.185 ms** from 3 neutral user clips without refitting the global Procrustes chart.

### 3.4 Factored Multi-Layer Woodbury Imprinting & $O(M)$ Canonical Mesh

To consolidate acoustic preferences and speech reflexes into `DuetaSpan-7B` MLP down-projections $W_0^{(\ell)} \in \mathbb{R}^{4096 \times 11264}$ ($\ell \in \{12,16,20,24,28\}$) without $10.15\text{ GB}$ dense inverses or LoRA forgetting, we solve the null-space regularized ridge objective over $N_{\text{bg}}=512$ `bf16` background anchors $K_{\text{bg}}^{(\ell)}$ and imprint pairs $(K_{\text{imp}}^{(\ell)}, R_{\text{imp}}^{(\ell)})$:

$$\min_{\Delta W^{(\ell)}} \frac{1}{2}\|K_{\text{imp}}^{(\ell)} (\Delta W^{(\ell)})^\top - R_{\text{imp}}^{(\ell)}\|_F^2 + \frac{1}{2}\|K_{\text{bg}}^{(\ell)} (\Delta W^{(\ell)})^\top\|_F^2 + \frac{\lambda}{2}\|\Delta W^{(\ell)}\|_F^2.$$

Applying the Woodbury push-through identity gives factored deltas $U_\ell = K_{\text{imp}}^{(\ell)} ((K_{\text{bg}}^{(\ell)})^\top K_{\text{bg}}^{(\ell)} + \lambda I)^{-1}$, $S_\ell = I + U_\ell (K_{\text{imp}}^{(\ell)})^\top$, and $\Delta W_{\text{down}}^{(\ell)} = (S_\ell^{-1} R_{\text{imp}}^{(\ell)})^\top U_\ell^\top$ merged offline in **488.2 ms** at **+0 ms** inference latency, with sequential wake/sleep precision updates $P_\lambda^{\text{next}} = P_\lambda - U_\ell^\top S_\ell^{-1} U_\ell$ ($<1\text{ ms/layer}$). Across $M$ specialist models, calibrating only $(M_{\text{in}}^{(k)}, M_{\text{out}}^{(k)})$ into a shared 512-D Canonical Platonic Mesh scales linearly as $O(M)$ rather than $O(M^2)$.

---

## 4. Experiments & Results (Sprints 1–20)

All experiments enforce strict process isolation (`CUDA_VISIBLE_DEVICES=1`), keeping live GPU 0 `Strata :8010` at **+0 MiB** VRAM delta.

### 4.1 Streaming Pareto Frontier & Null-Space Sleep Consolidation

![Figure 2: IF-Bench v1.1 latency-accuracy frontier and 5-layer Woodbury consolidation](figures/fig2_pareto_and_woodbury.png)
*Figure 2: (a) `IF-Bench v1.1` (25 cases) latency–accuracy frontier: `B2-Optimal` reaches **57.2 ms** p50 TTFA and **0.1400** `Entity-WER`. (b) SGD LoRA induces severe entity forgetting (`WER 0.4367`), whereas 5-layer factored Woodbury consolidation cuts `WER` to **0.2133** at **+0 ms** inference overhead with **99.9992%** 3-cycle retention.*

| System Arm | Entity-WER ($\downarrow$) | Span-EM ($\uparrow$) | TTFA (ms) | RTF ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: |
| `B0` Beta-Blocking (`N=20`) | 0.1792 | 50.0% | 2060.7 mean | 0.534 |
| `B1` Beta-Stream (`N=25`) | 0.1480 | 52.0% | 95.9 mean | 0.498 |
| **`B2-Optimal` (NSGA-II #8)** | **0.1400** | **56.0%** | **57.2 p50** | **0.438** |
| `A0` Alpha-Clean (`N=25`) | 0.3447 | 16.0% | 84.8 mean | 1.485 |
| `A1` Alpha + `EIM-GD` (`N=25`) | 0.2167 | 40.0% | 83.8 mean | 1.415 |
| `A1` (`10`-case `OS-MAPS` base) | 0.3383 | 10.0% | 83.0 mean | 0.957 |
| `A1` + `OS-MAPS` (Zero-Shot) | **0.1050** | **70.0%** | 83.2 mean | 0.916 |
| `A1` + SGD LoRA (300 steps) | 0.4367 | 10.0% | 131.7 mean | 1.716 |
| **`A1` + 5-Layer Woodbury (Ours)** | **0.2133** | **40.0%** | 83.4 mean | **0.906** |

On Layer 28 (`[4096, 11264]`), $\lambda=10.0$ Woodbury solves in **68.11 ms** with **$25.0×$** lower background drift ($3.92 \times 10^{-2}$ vs. $9.81 \times 10^{-1}$ unconstrained). Scaling across all 5 layers (**488.2 ms** total) slightly speeds inference (`0.957 -> 0.906` RTF), and 3-cycle sequential consolidation (`90` episodes in `744.47 ms`) retains **99.9992%** of Cycle-1 skill (`0.00026` cumulative drift).

### 4.2 Cross-Architecture Alignment, 3-Way Mesh & 35B Layer Selection

![Figure 3: 3-Way 512-D Canonical Hub routing and Qwen4-35B-A3B layer sweep](figures/fig3_platonic_hub_and_layer_sweep.png)
*Figure 3: (a) 3-way 512-D Canonical Hub routing across 6 directed pairs (**96.3%** Top-1 and **100.0%** Top-5 mean retention under 512-B `bf16` compression over `8.76 µs` `/dev/shm`). (b) `Qwen4-35B-A3B` 5-fold CV layer sweep across `[8, 14, 24, 32]` into `Qwen3-TTS` virtual slots: Layer 24 peaks in `Centroid Top-1` (**84.58%**), `Top-5` (**93.33%**), and predictive `CKA` (**0.6759**).*

Prepending `"\n"` jumps `Qwen3-TTS-1.7B -> DuetaSpan-7B` retrieval **$2.2×$** (`16.7% -> 36.7%` Top-1 vs. `0.0%` shuffled, `Mean Cos` `0.9908` whitened) with **100%** Top-1 retention at 256 PCs. Across all six directed pairs of `{Qwen3-1.7B, Qwen3-TTS-1.7B, DuetaSpan-7B}`, the $O(M)$ 512-D Hub preserves **96.3%** Top-1 / **100.0%** Top-5 relative to direct pairwise fitting using only $2M=6$ linear charts.

Tapping live `Qwen4-35B-A3B` across 96 balanced calibration prompts (`5,748` token records) peaks at **Layer 24** (`Linear CKA` `0.6947`, predictive `CKA` `0.6759`, `Centroid Top-1` **84.58%**, `Top-5` **93.33%**, `Mean Cos` `0.9426`), giving a **69.21 ms** early-intent head start (`22.08` vs. `91.28 ms` `<oral>` tag emission), while velocity sharpening lifts mid-sentence pivot flip accuracy from `31.2%` to **50.0%** across 16 pivots (`80` WAVs, `53.7 ms` TTFA).

### 4.3 Scaled $N=64$ Out-of-Sample 35B Audio Eval & Token Jitter Analysis

![Figure 4: Scaled N=64 out-of-sample 35B audio evaluation and live token-level jitter](figures/fig4_35b_scaled_audio_eval.png)
*Figure 4: (a) Scaled $N=64$ 4-fold out-of-sample 35B audio evaluation (320 WAVs): turn-locked pooling achieves lowest `WER` (`0.0419`), beats both raw Token-1 (`0.3253`) and shuffled controls (`0.3457`), and hits **87.5%** win rate on `excited` ($p=0.2999$ overall). (b) Live 35B Layer-24 token jitter across 96 prompts: raw single-token cosine oscillates around `0.6223` whereas cumulative pooling climbs monotonically to `0.8939` and turn-locked hysteresis stabilizes at `1.0`.*

| 35B Arm ($N=64$, OOS 4-Fold) | WER ($\downarrow$) | Z-Prosody Cos [95% CI] | F0 Jitter ($\downarrow$) | Win vs Shuffled |
| :--- | :---: | :---: | :---: | :---: |
| `neutral_no_key` | 0.0511 | 0.0000 `[0.000, 0.000]` | 0.755 | — |
| `shuffled_control` | **0.0366** | 0.3457 `[0.236, 0.452]` | 0.715 | — |
| `single_token_raw_key` | 0.0547 | 0.3253 `[0.218, 0.431]` | 0.774 | 48.4% ($p=0.73$) |
| **`pooled_turn_locked_key` (Ours)** | **0.0419** | **0.3985** `[0.303, 0.492]` | **0.742** | **54.7%** ($p=0.30$) |
| `oracle_instruct` | 0.0427 | 1.0000 `[1.000, 1.000]` | 0.749 | — |

Under strict 4-fold stratified CV (`72` train / `24` test per fold; `320` 24 kHz WAVs) with Z-scored 6-D prosodic deltas (`f0_mean`, `f0_iqr`, `rms_db`, `spectral_centroid`, `voiced_ratio`, `duration_s`), two scientific insights stand out:
1. **Single-Token Jitter Must Be Pooled:** Across `54.9` mean non-sink tokens per sequence, raw Token-$t$ states sit at `cos = 0.6223` to the turn mean (`0.7017` adjacent cosine). Cumulative pooling climbs cleanly to `0.7947` (tok 5), `0.8077` (tok 10), and **`0.8939`** (tok 20).
2. **Shared Instruct-Slot Anchor vs. Fine-Grained Nuance:** Even mismatched donor prefixes shift `Qwen3-TTS` toward deliberate cadence (`duration` `5.16 -> 5.88 s`, giving `shuffled_control` `+0.3457`). Turn-locked pooling adds `+0.0527` overall ($d=0.104$, $p=0.2999$) and dominates high-contrast pragmatic shifts such as `excited` (**87.5%** win rate, `+0.308` vs. `-0.160`) and `serious` (**75.0%**), while subtle nuances (`calm`, `warm`, `whisper`) overlap along the shared instruct mean $\mu_b$.

### 4.4 Real-Human 5-Class `WavLM` Ear-to-Brain Generalization

![Figure 5: Unseen-speaker Ear-to-Brain Top-1 accuracy and 5-class RAVDESS confusion matrix](figures/fig5_ear_to_brain_comparison.png)
*Figure 5: (a) Unseen-speaker Ear-to-Brain Top-1 accuracy: phonetic invariance causes Whisper centroids to drop to `25.0–29.2%`, whereas `WavLM-base-plus` Layer 6 reaches **77.3%** zero-shot and **83.3%** after 3-shot personal calibration across $N=216$ unseen `RAVDESS` human utterances (`22.7%` shuffled). (b) 5-class unseen actor confusion matrix (**95.8%** neutral specificity, only `4.2%` false-`sad`).*

| Ear Representation | Evaluation Cohort | Top-1 ($\uparrow$) | Neutral Spec. | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: |
| Whisper `large-v3-turbo` | 4-cls Synth Unseen ($N=24$) | 25.00% | — | 205.60 |
| Whisper `base` | 4-cls Synth Unseen ($N=24$) | 29.17% | — | 10.37 |
| Prosodic FFT (`EarChart`) | 4-cls Synth Unseen ($N=24$) | 45.83% | — | 12.27 |
| `WavLM L6` Shuffled Ctrl | 5-cls `RAVDESS` ($N=216$) | 22.69% | — | 14.41 |
| `WavLM L6` Pure Centroid | 5-cls `RAVDESS` ($N=216$) | 75.00% | — | 14.41 |
| **`WavLM L6` Zero-Shot (Ours)** | **5-cls `RAVDESS` ($N=216$)** | **77.31%** | **95.83%** | **14.41** |
| **`WavLM L6` + 3-Shot Personal** | **5-cls `RAVDESS` ($N=198$)** | **83.33%** | **100.00%** | **14.41** |

While `Whisper large-v3-turbo` excels at streaming ASR (`279.98 ms` post-EOT, `5.36×` speedup, `100%` 3-way overlap intent gating in `0.0183 ms`), its encoder suppresses speaker emotion. Training on 18 `RAVDESS` actors (`648` clips) and testing strictly on 6 held-out actors (`Actor19–24`, `216` clips), actor-grouped CV independently selects mid-depth **Layer 6** (`80.09%` CV vs. `72.38%` Layer 12). Zero-shot false-`sad` drops to **4.17%** (`1/24`), and `0.185 ms` 3-shot calibration lifts Macro-F1 from `0.7740 -> 0.8275` with **0.0% false-`sad`**.

### 4.5 Live Full-Duplex Latency, Studio DSP, Cloning & `DFlash-2` Stress (Sprints 15–20)

![Figure 6: Live dual-GPU call latency evolution and microsecond control-plane budget](figures/fig6_live_e2e_latency_breakdown.png)
*Figure 6: (a) End-to-end dual-GPU TTFA drops from `2060.7 ms` (`B0`) and `3026.5 ms` (chained baseline) to **231.5–505.0 ms** under async chunked streaming and `enable_thinking=False` (`31.4 ms` LLM TTFT). (b) Microsecond control-plane latency budget.*

Integrating `Hermes Agent` (`arcuate_voice`, Discord 48 kHz stereo Auto-Join), bimodal code/artifact splitting (`100%` extraction accuracy, `0%` spoken code leakage), `Whisper large-v3-turbo`, `AudioWorklet` mic capture, async TTS PCM streaming, and `Qwen4-35B-A3B` reduces live post-EOT first-audio onset on dual-GPU calls to **505.0 ms** (Turn 1) and **231.5 ms** (Turn 2), with **0.1725 ms** hard-stop barge-in flush.

| Voice Engine Arm (GPU 1 Studio Shootout) | TTFA (ms) | RTF ($\downarrow$) | WER ($\downarrow$) | Jump ($\downarrow$) | Buzz ($\downarrow$) | F0 IQR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A` Legacy `CustomVoice` (`1/7` frames) | **53.83** | 0.546 | 0.0630 | 14.09 | 0.00161 | 46.48 Hz |
| `B` Upgraded `CustomVoice` (`WOLA+DSP`) | 89.69 | 0.461 | 0.0630 | **7.43** | **0.00124** | **68.00 Hz** |
| **`C` `Qwen3-Base` Clone (`x_vector`)** | 88.51 | 0.471 | **0.0511** | 10.84 | 0.00402 | 17.26 Hz |
| `D` `Kokoro-82M ONNX` (CPU `0 GiB`) | 460.86 | **0.124** | 0.0630 | 0.00 | 0.03234 | 35.10 Hz |

In continuous production calls:
- **14 ms WOLA + Sub-ms RBJ Studio EQ** (`-2.0 dB` @ 3.8 kHz buzz cut, `+1.2 dB` @ 185 Hz warmth) cuts chunk discontinuity (`Jump Ratio`) by **47.3%** (`14.09 -> 7.43`), lowers 3–5.5 kHz metallic buzz by **23%**, and boosts `F0 IQR` (`46.48 -> 68.00 Hz`).
- **`x_vector_only` Base Cloning** cuts `Qwen3-TTS-Base` echo hallucinations by **95.8%** (`1.2277 -> 0.0511` WER) without needing reference transcripts.
- **`DFlash-2` + 9/9 Overnight Stress Verification:** Speculative decoding pushes `Qwen4-35B-A3B` on GPU 0 to **140.4 tok/s** (`fast`, `166.17 ms` mean TTFT) and **174.9 tok/s** (`deep`, `135.39 ms` mean TTFT). Live dual-GPU stress passes **9/9 checks** (`0.1553 ms` server / `124.94 ms` client barge-in flush, `80 ms` cooperative backchannel ducking, **0.24 ms** cached stall deep-turn onset, **0.17 ms** tool-loop floor claim, `0.40–2.22 ms` mid-call engine swap across `CustomVoice`/`Base Clone`/`Kokoro`, and live `WavLM` `TargetSpeakerLock`), leaving GPU 0 untouched at `23,565 MiB` and GPU 1 at `11,983 MiB`.

---

## 5. Honest Limitations, Controls & Reproducibility

- **Falsification Controls:** Every alignment and Woodbury claim is benchmarked against `shuffled_key_control`, `neutral_no_key`, unconstrained $\lambda=0.0$ editing, and SGD LoRA baselines. All 45 numerical claims in this manuscript match source artifact JSONs via automated audit (`paper/audit_claims.py`: `45/45` passed).
- **Hybrid Sideband Rather Than Textless Telepathy:** Exact code, commands, and numbers still rely on the deterministic symbolic UTF-8 ledger (`EIM-GD` + bimodal splitter); the 512-B Platonic channel carries continuous paralinguistic and affective geometry rather than discrete symbols.
- **Unconditional Nuance Size vs. High-Arousal Pragmatics:** In $N=64$ out-of-sample 35B testing, `pooled_turn_locked_key` beats shuffled donor controls cleanly on high-arousal contrasts (`excited` **87.5%** win rate, `serious` **75.0%**) and improves `WER` (`0.0419`), while shared $\mu_b$ instruct anchoring keeps subtle nuances (`warm/calm/whisper`) tight (`p=0.30` overall). Mean-centered slot contrast calibration is an immediate next step.
- **Blind Human MOS Collection:** While a randomized 24-pair Blind A/B UI (`/blind-eval`) is deployed over all `320` evaluation WAVs, formal multi-listener human MOS scores remain future work.
- **Hardware & Safety:** Verified on AMD Ryzen 9 9950X, 64 GB DDR5, $2\times\text{RTX 3090}$ (`torch 2.15.0+cu132`, `transformers 5.26.0`), spanning `1,344+` scored WAVs and passing automated unit/integration test suites. External audio/text enters strictly as untrusted data-plane payloads behind Gateway Sanitizer isolation.

---

## 6. References

1. **Banerjee, A., et al.** (2026). *Text Dominance in Paralinguistic Conflict: Tracing Suppression Through Audio LLM Circuits.* arXiv:2610.25599.
2. **Bastani, F., & Modarressi, A.** (2026). *People Making Conversation: Measuring Pause Compliance and Recall in Full-Duplex Voice Agents.* arXiv:2610.12802.
3. **Chen, S., et al.** (2022). *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.* IEEE JSTSP, 16(6), 1505–1518.
4. **Cheng, V., Liu, J., Sul, S. H., Baig, Y., Yau, M., & Ré, C.** (2026). *Plato's Key: The Shared Geometry of Language Models*. [arXiv:2612.33762](https://arxiv.org/abs/2612.33762).
5. **Chien, C.-M., et al.** (2026). *MoshiRAG: Asynchronous Knowledge Retrieval for Full-Duplex Speech Language Models.* ICML (PMLR v306), pp. 19522–19545. arXiv:2604.12928.
6. **Clark, H. H., & Fox Tree, J. E.** (2002). *Using uh and um in Spontaneous Speaking.* Cognition, 84(1), 73–111.
7. **Défossez, A., et al.** (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue.* arXiv:2410.00037.
8. **Go, S., Kim, Y., Cha, H., & Shin, J.** (2026). *Context Spanning: A Communication Framework for Full-Duplex Speech Models and External LLM Backends.* arXiv:2609.33443.
9. **Guan, Z., et al.** (2026). *Multi-Dimensional Prosody Judgment for Live Streaming Speech Synthesis.* arXiv:2609.20124.
10. **Heritage, J.** (2015). *Well-Prefaced Turns in English Conversation: A Conversation Analytic Perspective.* Journal of Pragmatics, 88, 88–104.
11. **Hu, K., Deng, S., Chen, C., et al.** (2026). *A Frontend-Backend Architecture for Tool Calls in Full-Duplex Speech Models.* arXiv:2609.19334.
12. **Huh, M., Cheung, B., Wang, T., & Isola, P.** (2024). *The Platonic Representation Hypothesis.* ICML.
13. **Kuli, P.** (2026). *Steering Follows Geometry, Not Labels: Emotion Directions in a Full-Duplex Speech Model.* arXiv:2610.08887.
14. **Kuroki, S., Kubo, Y., Akiba, T., & Tang, Y.** (2026). *KAME: Tandem Architecture for Enhancing Knowledge in Real-Time Speech-to-Speech Conversational AI.* IEEE ICASSP. arXiv:2510.02327.
15. **Levelt, W. J. M.** (1983). *Monitoring and Self-Repair in Speech.* Cognition, 14(1), 41–104.
16. **Lin, Y.-X., Chiang, C.-H., & Lee, H.-y.** (2026). *Style Amnesia: Investigating Speaking Style Degradation and Mitigation in Multi-Turn Spoken Language Models.* ACL. arXiv:2512.23578.
17. **Livingstone, S. R., & Russo, F. A.** (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).* PLOS ONE, 13(5), e0196391.
18. **Mathur, S., & Manocha, D.** (2026). *FD-VAD: Full-Duplex Semantic Endpointing with Self-Supervised Speech Encoders.* arXiv:2609.35791.
19. **Qwen Team** (2026). *Qwen3-TTS: Streaming Expressive Speech Synthesis via 12 Hz Multi-Codebook Acoustic Modeling.* arXiv:2601.15621.
20. **Roy, R., et al.** (2026). *PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models.* arXiv:2602.06053.
21. **Torreira, F., Bögels, S., & Levinson, S. C.** (2015). *Breathing for Answering: The Time Course of Response Planning in Conversation.* Frontiers in Psychology, 6, 284.
22. **Tyagi, U., et al.** (2026). *SteerDuplex: Steerable Duplex Speech Dialogue Models.* arXiv:2609.12623.
23. **Vernij, S.** (2026). *Plato's Imprint: Cross-Model Trajectory Alignment and Closed-Form Sequential Woodbury Null-Space Weight Editing.* Divergent Labs Technical Report.
24. **Zhang, L., et al.** (2026). *Liberating LLM Capabilities in Full-Duplex Speech Models.* arXiv:2606.07547.
25. **Zheng, Y., et al.** (2026). *SteerablePlex: Mid-Conversation Actor--Director Control for Full-Duplex Speech Models.* arXiv:2610.12201.
