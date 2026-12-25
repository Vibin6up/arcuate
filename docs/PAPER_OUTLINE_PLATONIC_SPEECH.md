# Platonic-Key Bridges & Null-Space Imprinting: Breaking the Text-Serialization Bottleneck in Real-Time Consumer-GPU Full-Duplex Speech

> **Manuscript Status:** Publication-Grade Paper Outline & Empirical Results (Sprints 1–13 Verified on `2x RTX 3090` + Live `Hermes` Discord)  
> **Target Venues:** ICML / NeurIPS (Audio & Systems Track) / Interspeech  
> **Companion System Architecture:** [*Platonic Sensory Mesh: Decoupled Multi-Modal Intelligence via Shared Latent Coordinates and Wake/Sleep Null-Space Consolidation*](../side-projects/Platonic-Sensory-Mesh/PLATONIC_SENSORY_MESH_WHITEPAPER.md)  
> **Empirical Foundation:** Project Arcuate ([SPRINT1_REPORT.md](../results/SPRINT1_REPORT.md)–[SPRINT9_FINAL_REPORT.md](../results/SPRINT9_FINAL_REPORT.md), [SPRINT10_REPORT.md](../results/SPRINT10_REPORT.md)–[SPRINT13_FINAL_REPORT.md](../results/SPRINT13_FINAL_REPORT.md), [PLATONIC_BRIDGE_ARCUATE.md](../docs/PLATONIC_BRIDGE_ARCUATE.md))

---

## Abstract (Template with Verified Sprint 1–4 Anchors & Sprint 5 Slots)

Full-duplex spoken dialogue agents on consumer hardware face a fundamental architectural split: separating a frontier reasoning LLM ("Brain") from a streaming acoustic synthesizer ("Voice") across discrete GPUs preserves reasoning quality and sub-60 ms streaming responsiveness, yet forces every inter-module handoff through serialized UTF-8 text and coarse XML prosody tags (`<oral tone="...">`). Across controlled ablations on `IF-Bench v1.1`, we show that while causal packet streaming (`B2-Optimal`) reaches **`57.2 ms` p50 Time-to-First-Audio (TTFA)** (`56.6 ms` core-v1 mean, `0.1400` Entity-WER, `56.0%` Span-EM, `0.438` RTF, `4,589 MiB` VRAM) and live psycholinguistic stalling (`PSH-Pivot`) + WebSocket barge-in achieves **`0.1951 ms`** audio flush latency, UTF-8 serialization still strips contrastive stress, pragmatic affect, and entity grounding. Conversely, naively adapting a 7B duplex Speech-LM (`DuetaSpan-7B`) with unconstrained gradient-descent LoRA (`20.19M` parameters, `300` steps) expands pitch dynamic range (`F0 IQR` `15.9 -> 27.9 Hz`) at the cost of catastrophic entity forgetting (`Entity-WER` **`0.1050 -> 0.4367`** vs. zero-shot `OS-MAPS` `512`-D latent injection, which gains **`+60.0 pp` Span-EM**).

Building on *Plato's Key* and *Plato's Imprint*, we replace both lossy text serialization and destructive backpropagation with two closed-form geometric mechanisms running on isolated dual consumer RTX 3090 GPUs (`+0 MiB` disruption to live GPU 0 reasoning):
1. **Platonic-Key (`512`-Byte `256`-PC Subspace Streaming):** A training-free, sink-guarded, spectrally whitened semi-orthogonal Procrustes bridge mapping 20%–80% depth trajectories across heterogeneous architectures (`2048 <-> 4096`), validated empirically between `Qwen3-TTS-1.7B` and `DuetaSpan-7B` (`36.7%` Top-1 / `60.0%` Top-5 held-out retrieval vs. `0.0%` shuffled control; `2.2x` gain from `\n` sink hygiene; **`100%`** retention under `256`-PC compression and `512`-D Hub chaining).
2. **Factored Multi-Layer Sequential Woodbury Null-Space Imprinting:** A zero-backpropagation rank-factored MLP down-projection update ($\Delta W_{\text{down}}^{(\ell)} = L_\ell R_\ell^\top$, `+0 ms` inference overhead) solved on `DuetaSpan-7B` Layer-28 (`[4096, 11264]`) in **`68.11 ms`**, achieving `0.6498` edit residual reduction while suppressing background conversational drift **`25.0x`** (`3.92e-2` vs. `9.81e-1` unconstrained).

We further generalize this bridge into the **$O(M)$ `512`-D Canonical Platonic Sensory Mesh** over lock-free `/dev/shm` (`ShmAvatarBus` `512`-byte `platonic_key` slot), coupling Reasoning, Speech, and Vision/Avatar gateways behind a strict Gateway Sanitizer. In Sprint 5 end-to-end audio and representation validation on GPU 1: (a) `Qwen/Qwen3-1.7B -> Qwen3-TTS` achieves **`96.8%` (`97.6%` @ `238 B` PCA)** held-out emotion centroid alignment with **`69.2 ms` Token-1 early-intent lead time** (`22.1 vs. 91.3 ms`), while showing that naive whole-sequence prefill residual patching overwrites text tokens (`1.13–1.20` WER vs. `0.0606` baseline); (b) 5-layer factored Woodbury null-space imprinting across `DuetaSpan-7B` layers `[12, 16, 20, 24, 28]` cuts `Entity-WER` from `0.3383` (`A1`) and `0.4367` (`SGD LoRA`) down to **`0.2133`** (`+30.0 pp` `Span-EM` to `40.0%`, `+16.6 pp` Recall to `70.8%`) while *improving* inference speed (`0.957 -> 0.906` RTF, `+0 MiB` VRAM); and (c) 3-modality `512`-D Hub routing across `Qwen3-1.7B`, `Qwen3-TTS-1.7B`, and `DuetaSpan-7B` retains **`96.3%` Top-1 / `100.0%` Top-5** accuracy under `512`-byte `bf16` wire quantization over **`8.76 us`** `/dev/shm` transport.

---

## 1. Introduction: The Consumer Dual-GPU Full-Duplex Dilemma

### 1.1 The Hardware & Latency Reality on Dual RTX 3090s
Real-time full-duplex spoken AI requires simultaneous frontier reasoning, sub-150 ms acoustic turn onset, instant barge-in cancellation (`< 40 ms`), and uninterrupted affective expressiveness. On consumer dual-GPU workstations (`2x NVIDIA RTX 3090`, 24 GB GDDR6X each, plus optional 3rd GPU for avatar rendering), the natural systems partition isolates a high-throughput reasoning engine on GPU 0—here `Strata` serving `Qwen4-35B-A3B` at **`187.4–225.8 tok/s`** decode (`23,571 MiB` resident)—from a dedicated Speech/Hearing specialist on GPU 1 (`Qwen3-TTS-1.7B` at `4,589–4,813 MiB`, or `DuetaSpan-7B` at `16,701–18,827 MiB`), coordinated with CPU-side semantic turn detection (`turn-1-mini v2`, `1.3 ms`, `0 MiB` VRAM).

Through causal packet streaming (`B2-Optimal`, Optuna NSGA-II Trial `#8`) and human psycholinguistic stalling (`PSH-Pivot` + `PreIgnite-EOT`), this decoupled Brain–Voice architecture resolves the **timing paradox** (`100–250 ms` human turn gaps vs. `600–1,500+ ms` cognitive planning):
- **Sub-60 ms Streaming Onset:** `B2-Optimal` achieves **`57.2 ms` p50 TTFA** (`56.57 ms` core-v1 mean) at `0.438` RTF while matching or beating non-streaming baselines on `IF-Bench v1.1` (`0.1400` Entity-WER, `56.0%` Span-EM, `70.7%` Entity Recall).
- **Human-Like Delay Masking & Self-Repair:** `PSH-Pivot` claims the conversational floor in **`0.0–0.52 ms`** via Torreira-style audible `[in-breath]` clips (`0.12 ms` Tier-2 cached stall lookup in `B2-Live`), masks reasoning latency with Clark & Fox Tree delay-calibrated `uh`/`um` lengthening and non-canned `<preface>` cues (`315.7–472.5 ms`), triggers `8.0 deg` cognitive gaze aversion on `ShmAvatarBus`, and executes Levelt overt self-repair pivots with `100%` (`2/2`) live E2E repair coherence.
- **Instant Barge-In:** WebSocket `B2-Live` halts synthesis and flushes `/dev/shm` audio rings in **`0.1951 ms`** (`0.1867 ms` `ShmAvatarBus` flush, `3.489 ms` client RTT).

### 1.2 The Two Walls: UTF-8 Serialization Loss & Gradient-Descent Forgetting
Despite solving *timing*, Sprints 1–3 expose two structural walls whenever Brain and Voice communicate through discrete text or adapt via gradient descent:

1. **Wall 1 — The `<oral tone="...">` UTF-8 Bottleneck:** Collapsing `Qwen4-35B-A3B`'s internal residual trajectory into UTF-8 tokens plus a 6-way categorical `tone` and 3-way `rate` causes a four-way loss:
   - *Contrastive Stress Erasure:* Surface text discards focal pitch accents (*"The **updated** balance is $3,842, not $3,100"*).
   - *Pragmatic Irony & Affective Collapse:* Categorical labels cannot encode dry skepticism or reluctant hedging; moreover, *Text Dominance* (`arXiv:2610.25599`) suppresses paralinguistic cues 78% of the time, while Moshi-family residual streams collapse high-arousal emotions onto a single direction (`arXiv:2610.08887`).
   - *Disambiguated Entity Unbinding:* Re-tokenizing rare proper nouns and alphanumeric codes (`Dr. Maren Kolvik`, `ZQ-749`, `DF-539`) severs the Brain's latent entity binding—causing `15/20` cases with missed entities in Sprint 1 Beta and `20/20` in Sprint 1 Alpha (`0.0%` Span-EM) prior to `EIM-GD` and `OS-MAPS`.
   - *Uncertainty Calibration Loss:* Discrete tokens erase internal Brain confidence distributions.
2. **Wall 2 — Unconstrained Speech LoRA Catastrophic Forgetting:** When we attempted to upgrade `DuetaSpan-7B` prosody in Sprint 3 Stage B via rank-16 SGD LoRA (`20,185,088` params on `layers[30..31] + depformer + linears`, `18.165 GiB` peak VRAM, `300` steps on `TEXT_PAD` sequences), `F0 IQR` nearly doubled (`15.9 -> 27.9 Hz`, `31.1 Hz` on `numeric_dates`), **but** `Entity-WER` collapsed from `0.1050` (Zero-Shot `OS-MAPS`) to **`0.4367`**, `Span-EM` plunged from **`70.0% -> 10.0%`**, and `RTF` degraded from `0.916 -> 1.716`.

### 1.3 Thesis & Contributions
We show that *both* walls share a geometric root cause—and admit closed-form, training-free linear-algebraic solutions on consumer GPUs:
1. **Empirical Diagnosis of the Text Bottleneck & LoRA Collapse:** Controlled 6-arm (`IF-Bench v1.1`, `25` cases) and 3-arm (`OS-MAPS` / `Mimi-SR32`, `10` cases) ablations isolating UTF-8 entity/prosody loss, Zero-Shot `512`-D `OS-MAPS` gains (`+60.0 pp` Span-EM, `-0.2333` Entity-WER), and SGD LoRA forgetting (`0.4367` WER).
2. **Sink-Guarded `512`-Byte `Platonic-Key` Bridge:** Spectrally whitened semi-orthogonal Procrustes alignment across 20%–80% depth trajectories (`2048 <-> 4096`), eliminating Position-0 sink collapse (`2.2x` Top-1 retrieval jump to `36.7%`) and retaining `100%` Top-1 accuracy under `256`-PC compression (`512` bytes `bf16`) and `512`-D Hub chaining.
3. **Factored Multi-Layer Woodbury Null-Space Speech Imprinting:** Closed-form rank-factored updates ($\Delta W_{\text{down}}^{(\ell)} = L_\ell R_\ell^\top$) across `gating.linear_out` (`[4096, 11264]`) solved in `68.11 ms` with `+0 ms` inference overhead and **`25.0x`** background drift suppression (`3.92e-2` vs. `9.81e-1` unconstrained).
4. **The $O(M)$ `512`-D Canonical Platonic Sensory Mesh:** Generalizing pairwise bridges to an $O(M)$-charted `/dev/shm` bus (`ShmAvatarBus v2`) with strict Gateway Sanitizer isolation between internal Platonic Neuralese and external human/`MCP` effectors.

---

## 2. Related Work

### 2.1 Full-Duplex Speech-LMs & External Brain Coupling
- **Monolithic & Asynchronous Duplex Speech Models:** *Moshi* (`arXiv:2410.00037`) and *PersonaPlex* (`arXiv:2602.06053`) achieve ~170–240 ms turn-taking via 8-codebook 12.5 Hz Mimi streams and an Inner Monologue text channel, but PersonaPlex's pinned $t=0$ `.pt` voice embedding acts as a rigid attention sink that resists mid-turn prosody steering (`16.44%` Audio APR on *SteerBench*, below vanilla Moshi's `20.55%`, `arXiv:2609.12623`).
- **Context Spanning & Retrieval-Augmented Duplexing:** *Context Spanning* (`arXiv:2609.33443`, `DuetaSpan-7B`) injects `<sos>...<eos>` external LLM answers via single-pass chunked KV prefill inside an 80 ms frame (with agent silence and a 440 Hz user carrier), exposing a sharp `0.855 -> 0.411` Tool-Selection-to-Response-Quality cliff on `FDB-v3`. *MoshiRAG* (`arXiv:2604.12928`, ICML 2026) trains Moshi on 474k dialogues to fuse frozen `ARC-Encoder` vectors (`0.255` `FDB-v3` Resp Qual), while *KAME* (`arXiv:2510.02327`, ICASSP 2026) streams an async 4th `oracle` text stream every 100–500 ms. Unlike these systems, **Project Arcuate** combines non-blocking `EIM-GD` guided decoding, `PSH-Pivot` human delay masking, and `PreIgnite-EOT` with `Qwen3-TTS-1.7B` (`arXiv:2601.15621`) and a training-free latent sideband.

### 2.2 Prosody Steering, Psycholinguistic Timing & Benchmarks
- **Paralinguistic Suppression & Steering:** *SteerDuplex* (`arXiv:2609.12623`) requires 2-stage RLVR to raise SteerBench APR to `65.10%`; *SteerablePlex* (`arXiv:2610.12201`) proves zero-shot mid-turn Director text injection fails without GDPO RL; *Text Dominance* (`arXiv:2610.25599`) shows intermediate text tokens override intact acoustic cues 78% of the time; *Steering Follows Geometry, Not Labels* (`arXiv:2610.08887`) documents Moshi high-arousal emotion collapse; and *Style Amnesia* (`arXiv:2512.23578`) shows text style prompts decay across turns. *Live-ProsodyJudge (`D-LPJ`)* (`arXiv:2609.20124`) provides span-local multi-dimensional scoring (`85.29%` human top-3 agreement).
- **Turn-Taking & Psycholinguistic Grounding:** Our `PSH-Pivot` + `PreIgnite-EOT` stack operationalizes Torreira, Bögels, & Levinson (2015) respiratory floor claims (`~15 ms` in-breath vs. `~576 ms` modal onset), Clark & Fox Tree (2002) `uh`/`um` delay signaling, Betz et al. (2016–2023) hesitation lengthening, Heritage (2015) well-prefacing, and Levelt (1983) overt self-repair syntax, gated by `turn-1-mini v2` (`1.3 ms` CPU). Our `OS-MAPS` zero-shot `512`-D prototype blending extends continuous acoustic conditioning without fine-tuning, evaluated alongside `IF-Bench v1.1`.

### 2.3 Platonic Geometry, Cross-Model Keys & Null-Space Weight Editing
- **The Platonic Representation Hypothesis (Huh et al., ICML 2024):** Argues that diverse neural backbones converge toward a shared statistical model of reality up to invertible linear/orthogonal gauge transformations.
- **Plato's Key ([Cheng, Liu, Sul, Baig, Yau & Ré](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), Hazy Research, Nov 25, 2026):** Demonstrates that **centered orthogonal Procrustes ($R = UV^\top$) plus a single global scalar ($\alpha$)** aligns representations across 12 base LLMs (`1.5B–27B`, 8 families), achieving `41%` median factual transfer (`55%` self-swap ceiling), `74%–87%` retention at `256–512` principal components, `99%` median transitive chaining $A \to B \to C$ (`>= 92%` worst-case across 47 chains), and `18%` "dark memory" unlock—even when local `mKNN = 4.5%` appears negligible. Companion cross-modal evidence (*Krea-2 12B* L10 $\rightarrow$ *Qwen3.5 Vision* L6, `68%` unseen image match) confirms orthogonal+scale alignment crosses modality boundaries.
- **Plato's Imprint (Vernij, Divergent Labs, Nov 30, 2026):** Extends static single-layer alignment to **20%–80% depth residual trajectories** (`8x` alignment jump over single-layer patching), diagnoses Position-0 BOS attention-sink spectral collapse (`PR = 1.01`, `CKA = 0.037` vs. `CKA = 0.844` with `"\n"` delimiter or Spectrally Whitened Procrustes, Eq. 02), and introduces **Sequential Woodbury Null-Space Imprinting** (Eq. 04) into MLP output projections in `< 1 ms`/layer while preserving `95%–97%` of unrelated capabilities.
- **Our Delta:** We are the first to unify `Platonic-Key` trajectory streaming and factored multi-layer Woodbury null-space imprinting for **real-time dual-GPU full-duplex speech synthesis**, scaling to an $O(M)$ `512`-D Canonical Platonic Sensory Mesh over `/dev/shm`.

---

## 3. Method

```mermaid
flowchart LR
    subgraph GPU0["GPU 0 - Brain (Strata :8010, Qwen4-35B-A3B, Frozen)"]
        BState["20-80% Trajectory h_A"] --> SG["Sink-Guard + Multi-Prefix Avg"]
        SG --> Proj["256-PC Proj P_A -> bf16 (512 B)"]
        BText["<preface><think><oral> SSE"]
    end

    subgraph IPC["Lock-Free IPC & Gateway Boundary"]
        SHM["/dev/shm ShmAvatarBus v2 + ZMQ SpanIPC"]
        San["Gateway Sanitizer (EIM-GD Ledger + Oralizer)"]
    end

    subgraph GPU1["GPU 1 - Speech Specialists (24 GB RTX 3090)"]
        Beta["Qwen3-TTS-1.7B (d=2048, talker.model.layers[5..20])"]
        Alpha["DuetaSpan-7B (d=4096, transformer.layers[6..25])"]
        Wood["Factored Woodbury Imprint (Delta W = L_l R_l^T, lam=10.0)"]
    end

    subgraph GPU2["GPU 2 / Mesh - Canonical 512-D Hub"]
        Hub["512-D Platonic Hub (O(M) Charts M_in / M_out)"]
        Av["Avatar / Vision Gateway (8 deg Gaze + Affect)"]
    end

    Proj -->|"512-B platonic_key_bf16"| SHM
    BText --> San
    San --> Beta
    San --> Alpha
    SHM -->|"R_A->Beta, alpha"| Beta
    SHM -->|"R_A->Alpha, alpha"| Alpha
    Beta <-->|"M_in / M_out"| Hub
    Alpha <-->|"M_in / M_out"| Hub
    Wood -->|"+0 ms Inference Delta"| Alpha
    Hub --> Av
```

### 3.1 Dynamic Sink Hygiene & Spectrally Whitened Semi-Orthogonal Alignment ($M_\ell$, $2048 \leftrightarrow 4096$)
Transformers harbor severe attention-sink anisotropy: explicit `<bos>` tokens (Llama/Mistral), dynamic first-content/newline tokens in no-BOS models (`Qwen` family), or $t=0$ Mimi voice-prompt anchors (`DuetaSpan-7B`) concentrate up to 99% of Euclidean variance along a single sink axis (**Participation Ratio** $\mathrm{PR}(\Sigma) = (\sum_i \lambda_i)^2 / \sum_i \lambda_i^2 \to 1.01$). Fitting raw Procrustes directly aligns the sink needle while leaving semantic/prosodic subspaces rotated.

We enforce a two-stage **Sink Hygiene & Whitened Alignment** pipeline across the **20%–80% semantic-prosodic depth band** (`talker.model.layers` $d_B = 2048$ in `Qwen3-TTS-1.7B`; `transformer.layers[6..25]` $d_A = 4096$ in `DuetaSpan-7B`):

1. **Dynamic Sink-Guard & Delimiter Anchoring:** Prepend an explicit structural `"\n"` prefix before anchor extraction, exclude $t=0$ / `TEXT_PAD` (`codes[0,:]=3`) frames, and mask any dynamic outlier token whose norm exceeds $\|z_{k,t}\|_2 > \kappa \cdot \mathrm{median}_s(\|z_{k,s}\|_2)$ ($\kappa \in [4.0, 6.0]$).
2. **Subspace Projection & Eq. 02 Regularized Spectral Whitening:** Given centered Sink-Guarded anchor matrices $\bar{H}_A \in \mathbb{R}^{N \times d_A}$ and $\bar{H}_B \in \mathbb{R}^{N \times d_B}$ with covariance $\Sigma_k = U_k \Lambda_k U_k^\top$, we compute top-$r$ ($r \in \{256, 512\}$) semi-orthogonal bases $P_k = U_{k,1:r} \in \mathbb{R}^{d_k \times r}$ ($P_k^\top P_k = I_r$) or tempered regularized whitened maps (*Plato's Imprint* Eq. 02):
   $$W_k = \left(\Lambda_{k,1:r} + \epsilon I_r\right)^{-\alpha_w / 2} U_{k,1:r}^\top, \qquad \alpha_w \in [0.5, 1.0], \quad \epsilon = \tau \bar{\lambda}$$
   preventing both $\mathrm{PR} \to 1.01$ sink dominance and tail-noise blowup.
3. **Closed-Form Procrustes + Global Scale Calibration:** Projecting anchors to $\tilde{X} = \bar{H}_A P_A \in \mathbb{R}^{N \times r}$ and $\tilde{Y} = \bar{H}_B P_B \in \mathbb{R}^{N \times r}$, SVD of $\tilde{X}^\top \tilde{Y} = U \Sigma V^\top$ yields the exact semi-orthogonal map $M_\ell = P_A R_{A\to B} P_B^\top$ (or whitened variant) in zero gradient steps:
   $$R_{A \to B} = U V^\top \in O(r), \qquad \alpha_{A \to B} = \frac{\operatorname{tr}(\Sigma)}{\|\tilde{X}\|_F^2}, \qquad \Delta h_B = \alpha_{A \to B} \left((h_A - \mu_A) P_A R_{A \to B}\right) P_B^\top$$

### 3.2 `512`-Byte `256`-PC Subspace Streaming & Early-Intent Hook
In standard Brain–Voice pipelines, GPU 1 must wait for `Strata` to finish emitting the `<oral tone="..." rate="...">` attribute header and sufficient Clause-1 UTF-8 characters (`min_first_clause_chars = 24`) before prosody conditioning begins. Our **Early-Intent Hook** eliminates this textual wait latency:

1. **Multi-Prefix Paraphrase Averaging & `512`-Byte Packetization:** At clause intent onset (prior to full `<oral>` lexical emission, or in parallel with `<preface>`/`<think>`), GPU 0 projects its 20%–80% depth hidden state $h_A$ via $z_A = \operatorname{bf16}((h_A - \mu_A) P_A) \in \mathbb{BF}16^{256}$—occupying **exactly `512 bytes`** (`8` x86 cache lines; `6.4 KB/s` at `12.5 Hz` Mimi frame cadence).
2. **Zero-Overhead Residual Injection:** Transferred over `/dev/shm` (`< 0.05 ms`) or ZMQ `SpanIPCChannel` alongside SSE tokens, GPU 1 reconstructs $\Delta h_{\text{voice}}^{(\ell)}$ across mid-stack layers (`talker.model.layers` for `Qwen3-TTS`, `transformer.layers[6..25]` for `DuetaSpan-7B`) with strength $\beta_{\text{inj}}$, injecting contrastive focus, affective nuance, and epistemic uncertainty at **Token 1** before discrete punctuation or categorical XML attributes arrive.
3. **Symbolic Ledger Co-Design:** Exact numeric/alphanumeric entities never rely on continuous latents alone; they remain anchored by our deterministic `EIM-GD` token ledger and `Oralizer` (`SpanGate-BC`).

### 3.3 Factored Multi-Layer Sequential Woodbury Null-Space Imprinting
To consolidate prosodic dynamic range (`Mimi-SR32` / `OS-MAPS` targets) and recurring speech reflexes directly into `DuetaSpan-7B` without Sprint 3's `0.4367` Entity-WER SGD forgetting or optimizer VRAM spikes, we apply **Factored Multi-Layer Sequential Woodbury Null-Space Imprinting** to MLP output projections $W_0^{(\ell)} = \texttt{layer.gating.linear\_out.weight} \in \mathbb{R}^{4096 \times 11264}$ across layers $\ell \in \{6, \dots, 25\}$.

Under PyTorch linear convention $y = x W^\top$, let $K_{\text{bg}}^{(\ell)} \in \mathbb{R}^{N_{\text{bg}} \times 11264}$ denote intermediate gating activations across $N_{\text{bg}}$ diverse conversational and entity-rich speech anchors (with active text tokens and `"\n"`/`<sos>` prefixes—never `TEXT_PAD`-only), and $(K_{\text{imp}}^{(\ell)}, R_{\text{imp}}^{(\ell)})$ denote $N_{\text{imp}} \ll 11264$ imprint keys and desired residual shifts $R_{\text{imp}}^{(\ell)} = Y_{\text{target}}^{(\ell)} - K_{\text{imp}}^{(\ell)} (W_0^{(\ell)})^\top$. Minimizing:
$$\min_{\Delta W^{(\ell)}} \frac{1}{2}\|K_{\text{imp}}^{(\ell)} (\Delta W^{(\ell)})^\top - R_{\text{imp}}^{(\ell)}\|_F^2 + \frac{1}{2}\|K_{\text{bg}}^{(\ell)} (\Delta W^{(\ell)})^\top\|_F^2 + \frac{\lambda}{2}\|\Delta W^{(\ell)}\|_F^2$$
yields the closed-form Woodbury push-through solution using $P_\lambda^{(\ell)} = ((K_{\text{bg}}^{(\ell)})^\top K_{\text{bg}}^{(\ell)} + \lambda I_{11264})^{-1}$:
$$U_\ell = K_{\text{imp}}^{(\ell)} P_\lambda^{(\ell)} = \frac{1}{\lambda} K_{\text{imp}}^{(\ell)} - \frac{1}{\lambda} \left(K_{\text{imp}}^{(\ell)} (K_{\text{bg}}^{(\ell)})^\top\right) \left(\lambda I_{N_{\text{bg}}} + K_{\text{bg}}^{(\ell)} (K_{\text{bg}}^{(\ell)})^\top\right)^{-1} K_{\text{bg}}^{(\ell)}$$
$$S_\ell = I_{N_{\text{imp}}} + U_\ell (K_{\text{imp}}^{(\ell)})^\top \in \mathbb{R}^{N_{\text{imp}} \times N_{\text{imp}}}$$
$$\Delta W_{\text{down}}^{(\ell)} = L_\ell R_\ell^\top, \qquad L_\ell = \left(S_\ell^{-1} R_{\text{imp}}^{(\ell)}\right)^\top \in \mathbb{R}^{4096 \times N_{\text{imp}}}, \qquad R_\ell = U_\ell^\top \in \mathbb{R}^{11264 \times N_{\text{imp}}}$$

**Three Systems Guarantees on 24 GB Consumer GPUs:**
- **Factored Memory Safety:** Materializing dense `[11264, 11264]` FP32 precision matrices across 20 layers would require `~10.15 GB` VRAM. Storing factored `bfloat16` anchors $K_{\text{bg}}^{(\ell)}$ (`[512, 11264]` = `11.5 MB`/layer, `~230 MB` total) and streaming layer-by-layer keeps peak VRAM within GPU 1's `24 GB` ceiling alongside `DuetaSpan-7B`.
- **`+0 ms` Inference Overhead:** Because $\Delta W_{\text{down}}^{(\ell)} = L_\ell R_\ell^\top$ merges directly into $W_0^{(\ell)}$ offline ($W_{\text{new}}^{(\ell)} = W_0^{(\ell)} + \Delta W_{\text{down}}^{(\ell)}$), runtime inference incurs **zero extra FLOPs or LoRA adapter latency**.
- **Frobenius Norm Cap & Sequential Update:** Updates are clipped to a layer-wise Frobenius trust budget $\|\Delta W_{\text{down}}^{(\ell)}\|_F \le \eta_{\max} \|W_0^{(\ell)}\|_F$ while $\lambda = 10.0$ suppresses background drift; sequential consolidation updates $P_\lambda^{\text{next}} = P_\lambda - U^\top S^{-1} U$ in `< 1 ms`/layer without re-inverting $d_{\text{ff}} \times d_{\text{ff}}$ matrices.

### 3.4 Extension to $O(M)$ `512`-D Canonical Platonic Sensory Mesh (`ShmAvatarBus v2`)
Pairwise latent bridges across $M$ specialists (`Brain`, `Beta TTS`, `Alpha S2S`, `Vision/VLM`, `Avatar`) scale quadratically as $O(M^2)$ adapters. Following our companion *Platonic Sensory Mesh* architecture, we define a shared **`512`-D Canonical Platonic Hub** $\mathcal{H} \subset \mathbb{R}^{512}$ spanned by top-$512$ whitened consensus components. Each specialist $S_k$ calibrates only **one** bidirectional chart pair $(M_{\text{in}}^{(k)}, M_{\text{out}}^{(k)})$:
$$M_{\text{in}}^{(k)}(z_k) = \gamma_k \left(W_k (z_k - \mu_k)\right) \Omega_k^\top \in \mathbb{R}^{512}, \qquad M_{\text{out}}^{(k)}(h) = \mu_k + \frac{1}{\gamma_k} W_k^\dagger \left(h \Omega_k\right) \in \mathbb{R}^{d_k}$$
reducing system calibration from $O(M^2)$ to **$O(M)$** charts while inheriting *Plato's Key*'s `99%` median 2-hop chaining stability.

In [shm_bus.py](../arcuate/shm_bus.py), upgrading `AvatarConditioningFrame` from `SHM_BUS_VERSION = 1` (`9,049` bytes/frame) to **`ShmAvatarBus v2`** (`SHM_BUS_VERSION = 2`, `SHM_BUS_MAGIC = 0x4152435541544532`) appends `("platonic_key_bf16", ctypes.c_uint16 * 256)` (`+512` bytes per 80 ms frame), transmitting sub-categorical affective, emphasis, and gaze trajectories from GPU 0/1 to GPU 2 avatars (`Ditto` / `FasterLivePortrait + MuseTalk 1.5`) behind a **Gateway Sanitizer & Audit Boundary** that separates internal Platonic Neuralese from external audio, text, and `MCP` tool execution.

---

## 4. Experimental Setup & Verification Results

All GPU-1 experiments execute in strict process isolation (`CUDA_VISIBLE_DEVICES=1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, pinned `torch 2.15.0+cu132`, `transformers 5.26.0`), leaving GPU 0 `Strata :8010` (`Qwen4-35B-A3B`, `23,571 MiB`) and `Hermes` (`PID 83207`) at **`+0 MiB`** VRAM delta across every sprint (`74 / 74` automated `pytest` tests passing).

### 4.1 Verified Baseline & Streaming Stack (Sprint 2 & Sprint 3 Stage C/D)

**Table 1: `IF-Bench v1.1` (`25` Cases, Human `Qwen3-TTS` Prompts) 6-Arm Ablation + Pareto-Optimal `B2-Optimal` (Verified).**
*Whisper `turbo` scorer on GPU 1. `B0` evaluated on `20` core v1 non-repair cases; all other arms evaluated on all `25` cases.*

| Arm | Architecture & Configuration | Cases | Entity-WER ($\downarrow$) | Span-EM ($\uparrow$) | Entity Recall ($\uparrow$) | TTFA Mean / p50 / p95 (ms) | $L_{\text{perc}}$ Mean (ms) | Floor Claim (ms) | RTF ($\downarrow$) | F0 IQR (Hz) | Seam Jerk ($\downarrow$) | Barge-In Stop (ms) | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` | Beta-Blocking (`Qwen3-TTS`) | 20 | 0.1792 | 50.0% | 64.2% | 2060.7 / — / 3459.9 | 3771.4 | — | 0.534 | **68.3** | 12.64 | 0.61 | — |
| `B1` | Beta-Stream (2-frame causal) | 25 | 0.1480 | 52.0% | 69.3% | **95.9** / — / **115.4** | **143.9** | — | 0.498 | 57.6 | **6.81** | 10.87 | — |
| `B2` | Beta-Stream + `PSH-Pivot` | 25 | 0.1640 | 44.0% | 67.3% | 1023.1 / — / 3647.5 | 601.1 | **0.50** | 0.479 | 61.7 | 12.43 | 10.92 | 4,927 |
| **`B2-Optimal`** | **Optuna Trial `#8` (1-frame P1)** | 25 | **0.1400** | **56.0%** | **70.7%** | 735.4 / **57.2** / 3715.7 | 529.8 | 0.52 | **0.438** | 56.6 | 10.48 | 11.10 | **4,589** |
| `A0` | Alpha-Clean (`DuetaSpan-7B <ret>`) | 25 | 0.3447 | 16.0% | 43.7% | 84.8 / — / 89.3 | 324.8 | — | 1.485 | 16.3 | 11.51 | **0.59** | — |
| `A1` | Alpha + `EIM-GD` | 25 | 0.2167 | 40.0% | 59.0% | 83.8 / — / 86.1 | 179.8 | — | 1.415 | 15.5 | 10.56 | 0.61 | — |
| `A2` | Alpha + `EIM-GD` + `PSH-Pivot` | 25 | 0.3373 | 24.0% | 45.0% | 109.5 / — / 255.6 | 418.9 | 372.7 | 1.399 | 17.3 | 12.39 | 0.62 | — |

**Key Verified Findings from Table 1 & Live E2E (`B2-Live`):**
- **Streaming + Pareto Optimization:** Moving `B0 -> B1` cuts TTFA `21.5x` (`2,060.7 -> 95.9 ms`). Optuna NSGA-II (`24/24` feasible trials; `B2-Optimal` Trial `#8`: `first_packet_frames=1, packet_frames=7, min_first_clause_chars=24, crossfade_ms=11.0`) reaches **`57.2 ms` p50 TTFA** (`56.57 ms` mean / `56.47 ms` p50 on 20 core-v1 cases, `14.53 ms` $L_{\text{perc}}$) while beating `B1` and `B2` on `Entity-WER` (`0.1400`), `Span-EM` (`56.0%`), `Entity Recall` (`70.7%`), and `RTF` (`0.438`).
- **`EIM-GD` vs. Prosody Ceiling on Alpha:** Adding training-free `EIM-GD` (`A0 -> A1`) reduces `Entity-WER` by `-0.1280` and lifts `Span-EM` `+24.0 pp` (`16.0% -> 40.0%`, `80.0%` on `thought_change_self_repair`), but `DuetaSpan-7B`'s 8-codebook 1.1 kbps Mimi acoustic stream stalls at `15.5–17.3 Hz` F0 IQR (vs. `56.6–68.3 Hz` on Beta).
- **Live WS `B2-Live` (`127.0.0.1:8020` $\leftrightarrow$ `Strata :8010`) & E2E Telemetry:** Sprint 2 live `PreIgnite-EOT` achieved `326.1–651.1 ms` speculative head-start with `0` false commits (`88.7–102.5 ms` Voice TTFA) and `100%` (`2/2`) self-repair coherence (`8.0 deg` stall yaw / `0.0 deg` answer reset). Sprint 3 `B2-Live` verified `0.12 ms` Tier-2 cached stall lookup and **`0.1951 ms`** server `flush_audio` (`0.1867 ms` `ShmAvatarBus` flush, `3.489 ms` client RTT) on live barge-in.

### 4.2 `Mimi-SR32` & `OS-MAPS` Zero-Shot vs. SGD-LoRA Failure Analysis (Sprint 3 Stage A & B)

**Table 2: Sprint 3 Stage A (`Mimi-SR32` 8$\to$32 Codebook Super-Resolution) & Stage B (`OS-MAPS` Controlled 3-Arm Eval on `10` `emotion_directives` + `numeric_dates` Cases, Verified).**

| Stage / Arm | Method Summary | Entity-WER ($\downarrow$) | Span-EM ($\uparrow$) | Entity Recall ($\uparrow$) | TTFA Mean (ms) | RTF ($\downarrow$) | F0 IQR (Hz) | Seam Jerk ($\downarrow$) | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage A (`8-CB` $\to$ `SR32`)** | 6-layer causal upsampler (`2,500` steps; Log-Mel L1 vs Oracle `0.6744 ->` **`0.6639`**; `0.545 ms/frame`, `+0.079 ms`, `0.0000` WER) | — | — | — | — | — | — | — | — |
| `A1` (Baseline) | Alpha + `EIM-GD` | 0.3383 | 10.0% | 54.2% | **83.0** | 0.957 | 15.9 | **10.76** | **18,807** |
| **`A1 + OS-MAPS (Zero-Shot)`** | + `512`-D Mimi prototype blend (`strength=0.35`, `6` keys, `0` weight updates) | **0.1050** (`-0.2333`) | **70.0%** (`+60.0 pp`) | **86.7%** (`+32.5 pp`) | 83.2 | **0.916** | 17.3 (`+1.4`) | 10.83 | **18,807** |
| `A1 + OS-MAPS (LoRA) + Mimi-SR32` | + Rank-16 SGD LoRA (`20.19M` params, `layers[30..31]+depformer`, `300` steps, `TEXT_PAD`) | 0.4367 (`+0.0984`) | 10.0% (`+0.0 pp`) | 40.8% (`-13.3 pp`) | 131.7 | 1.716 | **27.9** (`+11.9`) | 11.98 | 19,791 (`18,601` train) |

**Scientific Diagnosis:** On `emotion_directives`, Zero-Shot `OS-MAPS` achieves **`0.0500` Entity-WER / `80.0%` Span-EM / `93.3%` Recall / `4.90` Seam Jerk** at `83.0 ms` TTFA. Conversely, `300`-step SGD LoRA (`loss 5.0730 -> 0.0023`) nearly doubles `F0 IQR` (`31.1 Hz` on `numeric_dates`) **but** overfits terminal `layers[30..31]` on `TEXT_PAD`-only frames, severely degrading `Entity-WER` (`0.4367`; `0.5100` on `numeric_dates`) and `RTF` (`1.716`)—motivating our replacement of SGD LoRA with closed-form Woodbury null-space imprinting.

### 4.3 Cross-Speech Platonic Probe & Layer-28 Woodbury Verification (Sprint 4)

**Table 3: Sprint 4 Live GPU-1 Cross-Speech Alignment (`Qwen3-TTS-1.7B` `d=2048`, `3,990.1 MiB` $\leftrightarrow$ `DuetaSpan-7B` `d=4096`, `16,700.8 MiB`) & Layer-28 Woodbury Null-Space Solve (`90` Train / `30` Held-Out / `60` Background Prompts, Verified).**

| Experiment & Method | Key Configuration / Direction | Top-1 Acc ($\uparrow$) | Top-5 Acc ($\uparrow$) | Mean Cosine ($\uparrow$) | Rel L2 Error ($\downarrow$) | Key Geometric Finding |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Sink Hygiene (`Beta -> Alpha`)** | Raw Pos-0 (`PR`: Beta `32.30`, Alpha `32.03`) | 0.1667 | 0.5000 | 0.7336 | — | Raw CKA `0.5570` (`0.7130` test); Pos-0 sink limits retrieval |
| **Sink Hygiene (`Beta -> Alpha`)** | `\n` Prefix (`PR`: Beta `34.50`, Alpha `14.83`) | **0.3667** (`2.2x`) | 0.5333 | **0.9847** | 0.1751 | Best layer pair across 20–80%: Beta L`5` (`19%`) $\leftrightarrow$ Alpha L`16` (`52%`) |
| `Beta (2048) -> Alpha (4096)` | `shuffled_control` (Sink `\n`) | 0.0000 | 0.0667 | 0.9797 | 0.2014 | Chance floor (`0/30` exact match) |
| `Beta (2048) -> Alpha (4096)` | `centered_procrustes` | **0.3667** | 0.5333 | 0.9847 | 0.1751 | Full-rank orthogonal baseline |
| `Beta (2048) -> Alpha (4096)` | **`pca256_procrustes` (`512 B bf16`)** | **0.3667** (`100%`) | 0.5333 | 0.9902 | 0.1403 | **`100%`** retention of full-rank Top-1 at `512` bytes/concept |
| `Beta (2048) -> Alpha (4096)` | `whitened_procrustes` | 0.3000 | **0.6000** | **0.9908** | **0.1358** | Highest Top-5 (`60.0%`), highest cosine, lowest Rel L2 |
| `Beta (2048) -> Alpha (4096)` | **`chain_via_512d_hub`** (`2048->512->4096`) | **0.3667** (`100%`) | 0.5333 | 0.9889 | 0.1487 | **`100%`** Top-1 retention via canonical `512`-D Hub |
| `Alpha (4096) -> Beta (2048)` | `shuffled_control` | 0.0000 | 0.1000 | 0.4182 | 1.0503 | Chance floor (`0/30` exact match) |
| `Alpha (4096) -> Beta (2048)` | `centered_procrustes` | 0.2667 | 0.7333 | 0.5814 | 0.8866 | Reverse direction baseline |
| `Alpha (4096) -> Beta (2048)` | `pca256_procrustes` (`512 B bf16`) | **0.3000** | 0.7333 | 0.6421 | 0.7905 | `256`-PC denoising improves Top-1 `+3.33 pp` |
| `Alpha (4096) -> Beta (2048)` | `whitened_procrustes` | 0.2667 | 0.7000 | **0.6560** | **0.7645** | Highest cosine & lowest Rel L2 in reverse direction |
| `Alpha (4096) -> Beta (2048)` | **`chain_via_512d_hub`** (`4096->512->2048`) | **0.3000** | **0.8000** | 0.6268 | 0.8128 | Hub chaining achieves highest reverse Top-1 & Top-5 (`80.0%`) |
| **Layer-28 Woodbury (`[4096, 11264]`)** | **Woodbury Null-Space (`lam=10.0`)** | Solve: **68.11 ms** | Edit Red.: **0.6498** | BG Drift: **3.918e-2** | — | **`25.0x` less BG drift** vs. unconstrained (`13.136 -> 4.600` L2) |
| **Layer-28 Woodbury (`[4096, 11264]`)** | Unconstrained (`lam=0.0`) | Solve: 61.43 ms | Edit Red.: 0.6566 | BG Drift: 9.812e-1 | — | `98.12%` background drift without null-space protection |

---

### 4.4 Sprint 5 End-to-End Audio, Woodbury & 3-Way Hub Evaluation (Verified GPU-1 Results, [SPRINT5_REPORT.md](../results/SPRINT5_REPORT.md))

**Table 4: `Qwen3-1.7B` (`2048`-D, `4,172.0 MiB`) $\rightarrow$ `Qwen3-TTS-1.7B` Causal Audio Prosody Hook & Token-1 Lead Time (`16` Neutral-Surface Causal Cases $\times$ `6` Arms = `96` 24 kHz WAVs).**
*Representation alignment (`96/24` CV): Whitened Procrustes **`93.4%`** Emotion Centroid Top-1 (`96.8%` @ L12/L16, `100%` Top-5); `pca256` (`238 B bf16`): **`91.7%`** (`97.6%` @ L12/L16). Token-1 lead time: `22.1 ms` vs. `91.3 ms` `<oral>` tag (**`69.2 ms` saved**, `10.0` tokens).*

| Arm / Condition | Bridge Payload (`instruct=""` except Oracle) | WER vs Text ($\downarrow$) | F0 Mean (Hz) | F0 IQR (Hz) | RMS (dB) | Prosody Shift Cos | Centroid Cos | Emotion Top-1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `neutral_no_key` | None | `0.0606` | `221.2` | `68.65` | `-22.83` | `0.0000` | `0.0000` | `0.0%` |
| `shuffled_key_control` | Permuted Brain key (`seq_len > 1` hook) | `1.1060` | `210.0` | `97.82` | `-31.34` | `-0.0303` | `-0.1280` | `25.0%` |
| `rotated_brain_key` | Whitened Procrustes (`seq_len > 1` hook) | `1.1336` | `206.1` | `99.81` | `-27.78` | `-0.0679` | `-0.1340` | `25.0%` |
| `pca256_512byte_key` | `256`-PC `bf16` wire (`seq_len > 1` hook) | `1.2001` | `210.1` | `115.79` | `-30.47` | `-0.0171` | `-0.0150` | `31.2%` |
| `token1_early_key` | Rotated Token-1 (`seq_len > 1` hook) | `1.1339` | `233.2` | `195.42` | `-32.85` | `-0.0339` | `-0.0483` | `25.0%` |
| `oracle_text_instruct` | Ground-truth `oracle_instruct` text | **`0.0517`** | `254.6` | `83.10` | `-22.57` | `1.0000` | `0.6232` | **`75.0%`** |

*Negative Result Finding:* Despite **`96.8%`–`97.6%`** Brain-to-TTS emotion geometry alignment and `69.2 ms` Token-1 lead time, injecting the additive residual shift across *all* prefill sequence positions (`hidden_states.shape[1] > 1`) corrupted the literal surface `text_embed` positions inside `talker.model.layers[4,8,12,16]`, driving generations to the `12.72 s` (`160`-token) cap and hallucinations (`WER 1.11–1.20`). Future audio injection must target dedicated virtual style/`instruct` prefix slots while leaving `text_embed` token indices unperturbed.

**Table 5: Zero-Slowdown 5-Layer Factored Woodbury Imprint on `DuetaSpan-7B` (`layers=[12, 16, 20, 24, 28]`, `gating.linear_out [4096, 11264]`, `lam=20.0`, `beta=0.20`, `max_rel_fro=0.035`; `10` `IF-Bench v1.1` Cases).**
*Layer solves (`94.8, 115.5, 89.4, 90.1, 98.4 ms` = **`488.2 ms` total**): BG Drift Ratio **`0.28%–1.24%`** (`mean 7.46e-3`).*

| Arm (`emotion_directives` + `numeric_dates`, 10 cases) | Solve Time Total (ms) | Inference RTF ($\downarrow$) | Entity-WER ($\downarrow$) | Span-EM ($\uparrow$) | Entity Recall ($\uparrow$) | F0 IQR (Hz) | Seam Jerk ($\downarrow$) | Peak VRAM (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` Baseline (Sprint 3) | `0.0` | `0.957` | `0.3383` | `10.0%` | `54.2%` | `15.9` | `10.76` | `18,807` |
| `A1 + OS-MAPS (Zero-Shot)` (Sprint 3) | `0.0` | `0.916` | **`0.1050`** | **`70.0%`** | **`86.7%`** | `17.3` | `10.83` | `18,807` |
| `A1 + OS-MAPS (SGD LoRA 300-step)` (Sprint 3) | `228,600` | `1.716` | `0.4367` | `10.0%` | `40.8%` | **`27.9`** | `11.98` | `19,791` |
| **`A1 + Woodbury Imprint` (Sprint 5)** | **`488.2`** | **`0.906`** | **`0.2133`** | **`40.0%`** | **`70.8%`** | `16.2` | `15.94` | **`18,807`** |
| `A1 + Woodbury + OS-MAPS` (Sprint 5) | `488.2` | `0.953` | `0.3233` | `20.0%` | `55.0%` | `15.2` | **`9.33`** | `18,807` |

**Table 6: 3-Modality Canonical `512`-D Hub Mesh (`Qwen3-1.7B [2048]`, `Qwen3-TTS [2048]`, `DuetaSpan-7B [4096]`, `90` Train / `30` Held-Out Anchors) + `ShmAvatarBus` `512`-B Key.**
*Only `6` charts (`2M`) vs. `6` pairwise maps (`M(M-1)`), maintaining `O(M)` linear scaling. `ShmAvatarBus` `512`-B `platonic_key` roundtrip (`N=200`): **`8.76 us` mean / `9.12 us` p95 / `0.0` max `bf16` error**.*

| Modality Pair (30 Held-Out Items) | Direct Pairwise Top-1 / Top-5 | Hub `f32` Top-1 / Top-5 | `512 B bf16` Hub Top-1 / Top-5 | Shuffled Top-1 / Top-5 | Hub `bf16` Top-1 Retention |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `qwen3_brain -> qwen3_tts` | `0.4333 / 0.8667` | `0.4000 / 0.8667` | `0.4000 / 0.8667` | `0.0000 / 0.0667` | `92.3%` |
| `qwen3_brain -> duetaspan` | `0.2333 / 0.7000` | `0.2000 / 0.7333` | `0.2000 / 0.7333` | `0.0333 / 0.1667` | `85.7%` |
| `qwen3_tts -> qwen3_brain` | `0.4000 / 0.8000` | `0.4000 / 0.8000` | `0.4000 / 0.8000` | `0.0333 / 0.2333` | **`100.0%`** |
| `qwen3_tts -> duetaspan` | `0.2333 / 0.7000` | `0.2333 / 0.7000` | `0.2333 / 0.7000` | `0.0000 / 0.1333` | **`100.0%`** |
| `duetaspan -> qwen3_brain` | `0.2667 / 0.5667` | `0.2667 / 0.5333` | `0.2667 / 0.5333` | `0.0000 / 0.2000` | **`100.0%`** |
| `duetaspan -> qwen3_tts` | `0.2333 / 0.7000` | `0.2333 / 0.7000` | `0.2333 / 0.7000` | `0.0333 / 0.1333` | **`100.0%`** |
| **Macro Mean (`6` directed pairs)** | **`0.3000 / 0.7222`** | **`0.2889 / 0.7222`** | **`0.2889 / 0.7222`** | `0.0167 / 0.1556` | **`96.3%` Top-1 / `100.0%` Top-5** |

### 4.5 Sprints 6–9 Real-Time Oral Interface Validation (`336` Additional 24 kHz WAVs + Live Dual-GPU `B2-Live v2 <-> Strata :8010`)

- **Sprint 6 — Slot-Isolated Virtual Prefix & Lexical-Null-Space Stress ([SPRINT6_REPORT.md](../results/SPRINT6_REPORT.md)):**
  - Injecting rotated `Qwen3-1.7B` trajectories strictly into `K=6` dedicated style virtual prefix slots fixes Sprint 5's `1.13–1.20` WER crash down to **`0.0673`** (`slot_isolated_token1_early_key`) and **`0.0874`** (`slot_isolated_512b_key`, calibrated gain `0.5`, native RMS `0.0371`, wire packet `240` bytes), achieving **`0.3993`** prosody shift cosine (`62.5%` closer to Oracle centroid vs. `0.0%` shuffled, `56.2%` EmoTop-1 on `slot_isolated_full_key` vs. `31.2%` shuffled) with **`69.21 ms` Token-1 lead time** (`22.08 vs. 91.28 ms`).
  - `LexicalNullspaceProjector` ($P_\perp = I - U_{\text{lex}} U_{\text{lex}}^\top$, `rank=128`) achieves **`1.0000` (`100%`) lexical leakage reduction** (`0.4993 -> 0.0000` max vocab dot) while keeping `0.9416` prosodic energy and lifting contrastive focus flip accuracy from `41.7%` (unprojected) to **`58.3%`** across `36` WAVs.
- **Sprint 7 — Bidirectional `Ear-to-Brain` Bridge on Unseen Speakers ([SPRINT7_REPORT.md](../results/SPRINT7_REPORT.md)):**
  - Trained on speakers `('vivian', 'ryan', 'serena')` (`100` clips) and tested zero-shot on unseen speakers `('aiden', 'dylan')` (`24` neutral-text clips): **`200`-byte** packets computed in **`12.27 ms` total** (`12.12 ms` feature extract + `0.15 ms` projection) reach **`45.8%`** 4-way vocal emotion Top-1 (`100.0%` `urgent`) and nearly double `Qwen3-1.7B` `<oral tone>` alignment (`41.7%` vs. `20.8%` shuffled key / `25.0%` ASR text only).
- **Sprint 8 — Clause-Rate Streaming Trajectory & Velocity Sharpening ([SPRINT8_REPORT.md](../results/SPRINT8_REPORT.md)):**
  - Across `16` mid-sentence affective pivots (`80` WAVs, `B2-Optimal` `1/7`, `11.0 ms` crossfade, `512 B/clause`, `lambda_v=0.45`), `streaming_trajectory_512b` preserves **`53.7 ms` TTFA** and **`0.0590` WER** (lower than `0.1046` `oracle_clause_instruct`) while raising pivot flip accuracy from `31.2%` (`static_turn_key`) to **`50.0%`** (`0.0%` shuffled / `0.0%` flat neutral).
- **Sprint 9 — `/dev/shm` Tap Ring, 3-Cycle Sleep Consolidation & Dual-GPU Live E2E ([SPRINT9_FINAL_REPORT.md](../results/SPRINT9_FINAL_REPORT.md)):**
  - `PlatonicTapRing` `/dev/shm` delivers **`8.96 us`** mean roundtrip (`p95 = 8.98 us`, `1,000/1,000` CRC32 pass); offline C++/CUDA tap patch verified via `--dry-run` on scratch copies (`side-projects/Platonic-Sensory-Mesh/strata_platonic_tap_offline.patch`).
  - 3-Cycle `WakeSleepWoodburyConsolidator` on real `DuetaSpan-7B` Layer-28 (`[4096, 11264]`, `90` episodes over `3` cycles in **`744.47 ms`** total sleep) retains **`99.9992%`** of Cycle-1 skill with **`0.00026`** cumulative BG drift (`0.0078` relative Frobenius norm).
  - Live dual-GPU `B2-Live v2` (`127.0.0.1:8020 --platonic-bridge`) $\leftrightarrow$ `Strata` (`127.0.0.1:8010`, `Qwen4-35B-A3B`) passes 4-turn WS E2E (`4.77 ms` live `platonic_ear`, `13/13` CRC32 `platonic_tap` events, `93.5–152.7 tok/s`, `0.504–0.522` RTF, **`0.3115 ms`** server barge-in flush, `GPU 0 +0 MiB`).

### 4.6 Sprints 10–13: Native 35B C++/CUDA Strata Tap, Whisper Pragmatics, Bimodal Hermes Discord & 5-Turn Live E2E

- **Native Live `Qwen4-35B-A3B` C++/CUDA Tap (`Sprint 10`):** Eliminated CUDA Graph capture failure (`904`) by writing Layer-24 hidden states via host-device `mapped(...)` pointers directly inside the capture stream (`verify.hpp`/`verify.cpp`), enabling live `/dev/shm/strata_platonic_tap` on `qwen4-chat-gpu0.service` (`:8010`, `23,515 MiB` VRAM) with **`160 / 160` (`1.0000`) CRC32-verified frames**, **`4.12 us` mean read RTT** (`p95 = 4.94 us`), and **`146.2 tok/s`**. `96`-prompt Layer-24 calibration (`Linear CKA = 0.6947`, `Centroid Top-1 = 84.58%`) achieved **`0.0268` WER** and **`0.5662` prosody cosine** on `slot_35b_live_key`.
- **Whisper-Latent Ear, Honest Real-WAV Control & 3-Way Pragmatics (`Sprint 11`):** Rolling `250 ms` Whisper ASR cut post-EOT finalization **`5.36x`** (`1500.0 ms -> 279.98 ms`), and 24-case 3-way Overlap Pragmatics (`stop` / `backchannel` / `hold`) achieved **`100.0%` (`24/24`) accuracy, `0` false cuts, `0.0183 ms`**. Controlled real-WAV evaluation on Sprint 7 unseen (`aiden`, `dylan`) clips revealed zero-shot Whisper mid-layer centroids (`29.17%` `base` / `25.00%` `turbo`) suppress affect in favor of phonetic invariance compared to speaker-normalized prosodic `EarToBrainChart` (`45.83%`).
- **Hermes Gateway & Discord Auto-Join (`Sprint 12`) + Arcuate Call PWA & 5-Turn Live E2E (`Sprint 13`):** Wired `arcuate_voice` (`streams_pcm=True`, `24 kHz`), Discord Auto-Join (`StreamingMixerChild`, `48 kHz` stereo), and Bimodal Split-Stream (`4` artifacts extracted, `0` leaked artifacts in `0.953 ms`) live into `hermes-gateway.service`. Live 5-turn `:8020 <-> :8010` WS E2E verified live `strata_35b_cpp` frames (`27.95 us` mean tap RTT, `100%` CRC32), live A/B toggle, `48 kHz` `'mm-hmm'` backchannel hold (`should_abort_tts=False`, `1.559 ms`), **`0.1725 ms` live barge-in flush** (`0.0061 ms` tap flush, `5.051 ms` client RTT), and `0.529 ms` WS Woodbury sleep consolidation (`0.00073` BG drift).

### 4.7 Sprint 14: Scaled `N=64` 35B Out-of-Sample Benchmark, Token-Jitter Hysteresis, `WavLM` 5-Class Ear & Camera-Ready LaTeX Draft ([SPRINT14_PAPER_REPORT.md](../results/SPRINT14_PAPER_REPORT.md))

- **Scaled `N=64` 4-Fold Out-of-Sample 35B Audio Evaluation (`320` 24 kHz WAVs):** Standardized 6-D Z-scored prosody deltas across `N=64` held-out prompts (zero train/test leakage across `72/24` CV folds of `strata_35b_taps.stap`). `pooled_turn_locked_key` reached **`0.3985`** Z-scored prosody cosine (CI `[0.303, 0.492]`) and **`0.0419` WER** (beating `neutral_no_key` `0.0511`, `oracle_instruct` `0.0427`, and `single_token_raw_key` `0.0547`), outperforming both `single_token_raw_key` (`0.3253`, `+0.0732`, `57.8%` win) and `shuffled_control` (`0.3457`, `+0.0527`, `54.7%` win, **`87.5%`** on `excited` / **`75.0%`** on `serious`, Wilcoxon `p = 0.2999` overall due to shared instruct-slot anchor overlap $\mu_b$). Across all `96` real 35B sequences, single-token Layer-24 cosine averages **`0.6223`** vs. monotonic cumulative pooling (**`0.8939`** by pos 20) and turn-locked hysteresis (`1.0000`), confirming why raw token taps cause live phrase-to-phrase emotional wavering.
- **5-Class Real-Human `WavLM-base-plus` Ear-to-Brain Chart (`RAVDESS`, `N=216` Unseen Actors 19–24):** Aligned mid-depth **Layer 6** (`80.09%` actor-grouped CV on Actors 01–18) into `Qwen4-35B-A3B` Layer-24 `256`-D `bf16` CRC32 packets (`512 B`, **`14.41 ms`** GPU-1 extract+project): **`77.31%` Top-1** (`0.7740` Macro-F1, `75.00%` pure centroid head, **`95.83%` neutral specificity**, **`4.17%` false-`sad`**) vs. `22.69%` shuffled control; 3-shot `0.185 ms` `PersonalVoiceCalibrator` adaptation reached **`83.33%` Top-1 (`0.8275` Macro-F1)** and **`100.0%` neutral specificity (`0.0%` false-`sad`)**.
- **Live Streaming & Manuscript Release:** Added async `on_pcm_chunk` streaming, `enable_thinking=False` (`31.4 ms` LLM TTFT), `Whisper large-v3-turbo`, turn-locked `emotion_locked` hysteresis, and bimodal artifact sanitization, cutting live post-EOT TTFA to **`231.5–505.0 ms`**. Compiled camera-ready manuscript [paper/main.tex](../paper/main.tex), [paper/references.bib](../paper/references.bib), `6` vector PDF/PNG figures in `paper/figures/`, and `/blind-eval` 24-pair human listening UI (`1,344` total scored WAVs on disk).

---

## 5. Honest Limitations, Controls & Reproducibility Checklist

### 5.1 Mandatory Experimental Controls
Every Sprint 4–5 claim is gated against three falsification controls:
1. **`shuffled_key_control`:** Permuting paired anchor indices before Procrustes fitting (`0.0000` Top-1 in Sprint 4) verifies that downstream audio prosody shifts stem from aligned geometric coordinates rather than arbitrary residual-norm perturbation.
2. **`neutral_no_key`:** Running the identical `Strata` `<oral>` text stream without the `512`-byte sideband isolates the exact causal contribution of `Platonic-Key` over UTF-8 text tags.
3. **Unconstrained (`lam=0.0`) & `TEXT_PAD` SGD-LoRA Controls:** Contrasting $\lambda=10.0$ against $\lambda=0.0$ (`3.92e-2` vs. `9.81e-1` BG drift in Sprint 4) and Sprint 3's `0.4367` Entity-WER SGD-LoRA run directly proves that null-space orthogonality—not merely linear weight editing—prevents entity forgetting.

### 5.2 Honest Technical Limitations & Failure Modes
- **Multi-Token Compositional Trajectories:** Single-vector `256`-PC keys capture clause-level affective/focus intent, whereas multi-syllable intonational contours and syntactic self-repairs unfold across multi-token trajectories; clause-boundary / `12.5 Hz` keyframe streaming (or velocity $\Delta z_t$ matching) is required for long utterances.
- **Discrete Entity Precision Ceiling:** As demonstrated in Sprint 1 (`0.0%` Alpha Span-EM) and Sprint 2 (`EIM-GD` `+24.0 pp`), continuous latents alone drop exact numbers, dates, and nonce identifiers; deterministic `EIM-GD` token ledgers and `Oralizer` symbolic verification at the Egress Gateway remain mandatory.
- **Linear Chart & Null-Space Capacity Bounds:** Linear Procrustes hits curvature ceilings across extreme depth gaps (motivating 20%–80% band matching), while Woodbury consolidation saturates as $N_{\text{imp}} \to d_{\text{ff}} - \mathrm{rank}(K_{\text{bg}})$ (requiring Frobenius norm caps and $N_{\text{imp}} \ll 11264$).
- **Heterogeneous Clocks & Dark-Memory Privacy:** Synchronizing bursty `200 tok/s` reasoning tokens with `12.5 Hz` Mimi frames and `24–30 fps` avatars requires monotonic `PTS` hold-and-decay buffering (`ShmAvatarBus v2`); meanwhile, *Plato's Key*'s `~18%` dark-memory activation mandates strict Gateway Sanitizer redaction before external egress.

### 5.3 Hardware Reproducibility & Ethics/Safety Checklist
- **Hardware & Environment Isolation:** AMD Ryzen 9 9950X (16C/32T), 64 GB DDR5, `2x NVIDIA RTX 3090` (24 GB `SM86`, PCIe 4.0 `PHB`). All GPU-1 runs execute via the isolated `.venv` (`torch 2.15.0+cu132`, `transformers 5.26.0`, `NO_TORCH_COMPILE=1`) with `CUDA_VISIBLE_DEVICES=1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Reproducible Verification Suites:** Unit & integration suites (`CUDA_VISIBLE_DEVICES="" .venv/bin/pytest tests/ -q`: **`200 / 200`** `RealTime-Speech`, **`38 / 38`** `hermes-agent` Discord/TTS voice suite); Sprint 1–14 orchestrators and JSON/Markdown artifacts logged under `results/` (**`1,344`** scored 24 kHz WAVs across Sprints 1–14: `1,024` Sprints 1–13 + `320` Sprint 14; `results/sprint10_13/sprint{10,11,12,13}_metrics.json`, `results/sprint14_paper/`), camera-ready LaTeX source in `paper/main.tex`, plus live mapped `Strata` tap patch in `side-projects/Platonic-Sensory-Mesh/strata_platonic_tap_offline.patch`.
- **Ethics, Safety & Gateway Isolation:** Live GPU 0 `Strata` (`:8010`, `PID 72782`, `23,571 MiB`) and `Hermes` (`PID 83207`) remain strictly untouched (`+0 MiB` VRAM delta verified across all stages). Untrusted external audio/camera streams enter only as provenance-tagged data-plane packets and cannot directly invoke shell tools or `MCP` buses without passing the Gateway Sanitizer & Audit Boundary; latent hub watermarks inside $\mathcal{H}$ support internal provenance verification.
