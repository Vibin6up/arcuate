# Project Arcuate — Living Literature Map (`docs/LITERATURE.md`)

**Maintained By:** 6up Labs / Project Arcuate  
**Last Verified Update:** December 6, 2026  
**Parent Plan:** [PROJECT_ARCUATE_RESEARCH_PLAN.md](../PROJECT_ARCUATE_RESEARCH_PLAN.md)  
**Source Brief:** [gemini-research-brief-RTSpeech.md](../gemini-research-brief-RTSpeech.md)

---

## 1. How to Maintain This Living Map

### Tagging Taxonomy
Every entry is tagged with one or more functional domains so weekly arXiv sweeps can slot new work cleanly:
- `[CORE]` — Architectural foundations & prior art (`Moshi`, `PersonaPlex`, `Context Spanning`, `MoshiRAG`, `KAME`, `An LLM Is All You Need`).
- `[INJECT]` — External LLM knowledge, tool calling, RAG, structured content, and multimodal stream injection.
- `[PROSODY]` — Emotion conditioning, delivery/style transfer, circuit-level paralinguistics, and streaming expressive TTS/S2S models.
- `[TIMING]` — Lead/body splitting, speculative pre-EOT execution, "speak while thinking", and silence policies.
- `[BACKCHANNEL]` — Listener backchannels (`mm-hm`), fillers (`uh`/`um`), disfluency gating, and overlap continuation.
- `[VAD-TURN]` — Semantic endpointing, barge-in discrimination, speaker-enrolled turn detection, and multi-party floor control.
- `[BENCH]` — Benchmarks, metrics, contamination-resistant evals, and automated prosody/grounding judges.
- `[GROUNDING]` — Hallucination mechanisms, long-session memory decay, contextual logit biasing, and dual-brain memory.
- `[ADJACENT]` — Thinker–Talker adapters, Actor–Director protocols, escalation routers, and inner-monologue forcing.
- `[PSYCH]` — Psycholinguistics & conversation analysis (in-breaths, `uh` vs. `um`, prosodic lengthening, Levelt self-repair).

### Verification Rules (Strict)
1. **Never record an unverified arXiv ID or metric.** Verify primary title, authors, date, and metric scale before promotion from Inbox to Registry.
2. **Explicitly mark code/weight-only releases** (GitHub/Hugging Face without a companion arXiv paper) as `GitHub/HF-only`.
3. **Log metric scale explicitly** (`[0, 1]` normalized vs. `0–5` raw judge vs. `%` accuracy) to prevent cross-paper comparison errors.

### Update Log & Weekly Inbox

| Date | Action | Entries Added / Corrected | Notes |
|---|---|---|---|
| `2026-12-06` | Initial baseline compilation | 70+ verified papers/models across Areas 1–8 + Psycholinguistics + Hardware/Avatar stack | Audited against `gemini-research-brief-RTSpeech.md`; logged 6 critical corrections/scale clarifications |
| *Next Sweep* | *Weekly Inbox* | *Watch: ICASSP 2027 camera-readies, Qwen4-Omni / Moshi2 / Ditto successors* | Add candidates here prior to verification |

---

## 2. Critical Corrections & Scale Warnings (Audit vs. Initial Brief)

> [!WARNING]
> Keep these six verified corrections pinned whenever citing baseline tables or motivating novelty in Project Arcuate papers:

1. **PersonaPlex Mid-Conversation Injection Is Already Published—and Zero-Shot Fails (`arXiv:2610.12201`):** *SteerablePlex* (Oct 2026) demonstrated live Actor–Director text-stream injection on `personaplex-7b-v1` (`arXiv:2602.06053`) and proved **zero-shot mid-turn injection fails due to history drift** unless post-trained with RL (`GDPO`). Moreover, *SteerBench* (`arXiv:2609.12623`) shows `personaplex-7b-v1` scores **lower than vanilla Moshi on dynamic vocal steering (`16.44%` vs. `20.55%` Audio APR)** because its pinned $t=0$ `.pt` voice attention sink resists mid-call prosody shifts.
2. **Moshi High-Arousal Emotions Collapse Geometrically (`arXiv:2610.08887`, `arXiv:2512.23578`):** *Steering Follows Geometry, Not Labels* (Oct 2026) proved Moshi's residual-stream *sadness* direction steers cleanly, **but high-arousal emotions (*happy, angry, surprise*) collapse onto one shared geometric direction**. *Style Amnesia* (`arXiv:2512.23578`, ACL 2026) proved text-only style prompts decay across turns.
3. **Binary Listen-to-Speak Escalation Routing Is Already Solved (`arXiv:2611.01639`):** *Local or Escalate?* (Nov 2026) already solved post-training hidden-state escalation routing at the listen-to-speak boundary (**+27.1 pts** accuracy, **-31.5%** server TTFA). Novelty lies *intra-turn* (pre-EOT ignition, delay-calibrated stalls, and self-repair pivots).
4. **MoshiRAG (`arXiv:2604.12928`, ICML 2026 / PMLR v306) Is NOT Training-Free on Moshi:** Fine-tuned Moshi on **474,000 synthetic dialogues** to learn `⟨ret⟩` and additive frozen `ARC-Encoder` fusion; only the external retriever swap is plug-and-play.
5. **Metric Scale Disambiguations:**
   - *Context Spanning* (`arXiv:2609.33443` Table 4, FDB-v3): `0.411` (Context Spanning), `0.255` (MoshiRAG), `0.792` (GPT-Realtime), `0.718` (Gemini Live 3.1) are **normalized `[0, 1]`** Response Quality scores (~2.06/5 vs. ~3.96/5), whereas `3.924` vs. `0.765` (FDB-v1/v2 interruption) is raw **`0–5`**.
   - *People Making Conversation* (`arXiv:2610.12802`): Audio-duplex factual recall is **17–22%** vs. **41–60%** (text-history) under the **Claude Opus 5.5 judge**, and **12–15%** vs. **19–26%** under the **strict word matcher**.
6. **Phoenix-VAD (`arXiv:2509.20410`) Is 32B (48 GB VRAM):** Not a lightweight local sidecar; superseded on 24 GB GPUs by `turn-1-mini v2` (5.3M, 1.3 ms CPU), `VoxTurn` / `ShadowMe` (`arXiv:2610.21150`), `FD-VAD` (`arXiv:2609.35791`), and `JEV-VAD` (`arXiv:2611.15362`).

---

## 3. Categorized Paper Registry (2025 – Dec 2026 + Psycholinguistics)

### Area 1: External Knowledge & Content Injection `[CORE]` `[INJECT]`

- **`[CORE]` `[INJECT]` Context Spanning: A Communication Framework for Full-Duplex Speech Models and External LLM Backends** (`arXiv:2609.33443`, Sept 2026 — Seonghyeon Go, Yongwoo Kim, Hyeonjin Cha, Jaeho Shin, Mindlogic; `mindlogic-ai/Context-Spanning`).
  - *Mechanism:* Emits `<ret>`, voices lead-in speech while backend executes ($\mu=1.08\text{ s}, \sigma=0.41\text{ s}$), then injects raw `<sos>...<eos>` text into Moshi's inner-monologue stream via single-pass chunked KV prefill inside one 80 ms frame (agent audio = silence; user audio = 440 Hz sine carrier).
  - *Key Numbers (FDB-v3 `[0,1]`):* Tool Sel **0.855**, Arg Acc **0.567**, Resp Qual **0.411**, Pass Rate **0.470**, Take-Turn **95.0%**, Turn Latency **0.064 s**; TriviaQA `ref/resp` **91.1% / 83.8%**; 87 MCPToolBench++ & 38 Google SGD tools.
  - *Arcuate Takeaway:* Our primary baseline; exposes the exact `0.855 -> 0.411` voicing cliff, 1:1 KV bloat, prosody-blind silence spans, and 440 Hz deaf window.

- **`[CORE]` `[INJECT]` MoshiRAG: Asynchronous Knowledge Retrieval for Full-Duplex Speech Language Models** (`arXiv:2604.12928`, Apr 2026 / **ICML 2026, PMLR v306, pp. 19522–19545** — Chung-Ming Chien, Manu Orsini, Eugene Kharitonov, Neil Zeghidour, Karen Livescu, Alexandre Défossez, Kyutai).
  - *Mechanism:* Fine-tuned on 474k synthetic 3-role dialogues to emit `⟨ret⟩`, utter a 2–3 s Lead Portion during $\le 2\text{ s}$ retrieval, and fuse frozen `ARC-Encoder` text vectors element-wise into frame embeddings (rejected cross-attention).
  - *Key Numbers:* TriviaQA **78.2%** (vs. 22.8% Moshi), WebQ **68.9%** (vs. 26.6%), LlamaQ **80.6%** (vs. 62.3%), HaluEval **51.3%** (vs. 10.5%), GSM8K **43.2%** (vs. 2.1%); FDB-v3 Resp Qual **0.255**, Pass Rate **0.280**.

- **`[CORE]` PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models** (`arXiv:2602.06053`, Jan/Feb 2026 — Rajarshi Roy et al., NVIDIA; `nvidia/personaplex-7b-v1`).
  - *Mechanism:* 7B Moshi/Helium fine-tune conditioned at $t=0$ with `<system>` role text + `.pt` Mimi voice audio + 440 Hz user carrier pinned permanently as an attention sink for "Endless Conversations" (~2.5 min sliding dialogue window). Introduces **Service-Duplex-Bench**.
  - *Key Numbers:* Turn-taking ~170 ms, user-interruption TOR ~0.950 (~240 ms); SteerBench Audio APR **16.44%** (lower than vanilla Moshi's 20.55%).

- **`[CORE]` `[TIMING]` KAME: Tandem Architecture for Enhancing Knowledge in Real-Time Speech-to-Speech Conversational AI** (`arXiv:2510.02327`, Oct 2025 / **ICASSP 2026** — So Kuroki, Yotaro Kubo, Takuya Akiba, Yujin Tang, Sakana AI; `SakanaAI/kame`).
  - *Mechanism:* Adds a 4th `oracle` token stream to Moshi (12.5 Hz) fed progressively every 100–500 ms by an async backend LLM over partial ASR transcripts ("speak while thinking").
  - *Key Numbers:* Speech MT-Bench **2.05 $\rightarrow$ 6.43** at native S2S turn latency; forced-silence experiments prove long forced pauses destabilize Moshi.

- **`[INJECT]` A frontend-backend architecture for tool calls in full-duplex speech models** (`arXiv:2609.19334`, Sept 2026 — Ke Hu, Slyne Deng, Chen Chen et al., NVIDIA).
  - *Mechanism:* Duplex STT frontend emits delegation token to `Qwen3-235B-A22B` backend and injects results back via **prefill-and-repeat** into streaming TTS.
  - *Key Numbers:* **92–97%** single-turn tool recall, **81.2%** irrelevant-call rejection; beats `GPT-realtime-mini` and `Qwen3-Omni-30B-A3B` on EVA-Bench.

- **`[INJECT]` NemotronLabs VoiceChat: An Open Full-duplex Speech-to-Speech Model with Tool Calling Capabilities** (`arXiv:2609.21967`, Sept 2026 — Jagadeesh Balam et al., NVIDIA).
  - *Mechanism:* Parallel specialized output streams (agent text, audio tokens, structured function calls) + auxiliary RNN-T user ASR + streaming TTS.
  - *Key Numbers:* **82.5% tool-selection F1** (FDB-v3), **4.33/5** interruption quality (FDB-v1), **93%** backchannel resumption (FDB-v1.5), **2.00% TTS WER / 4.380 SQuIM-MOS**.

- **`[INJECT]` Liberating LLM Capabilities in Full-Duplex Speech Models (Listen-Write-Speak / LWS)** (`arXiv:2606.07547`, June 2026 / **COLM 2026** — Luoyuan Zhang et al.).
  - *Mechanism:* Tri-channel causal model simultaneously listening to audio, **writing** structured text/code/tables to a visual stream, and **speaking** natural summaries orally.
  - *Key Numbers:* **4.72** VoiceBench AlpacaEval, **92.6% writing-speaking consistency**, **~0.99 TOR / ~0.65 s** interruption lag.
  - *Arcuate Takeaway:* Direct inspiration for `OS-MAPS`'s dual `visual_artifact` + `oral_script` Brain protocol.

- **`[INJECT]` DuplexOmni** (`arXiv:2606.09186`, Jun 2026 — Muye Huang et al.) — Decouples streaming audio+video *Interaction Layer* from async *Thinking Layer* via Writer-Director synthetic training.
- **`[INJECT]` `[TIMING]` Heard Enough to Act: Early Tool Calling in Spoken Dialogue Systems** (`arXiv:2610.34653`, Oct 2026 — Yizhou Peng et al., NTU / AI Singapore) — Mid-utterance incremental tool execution trained on 786 h dialogues (48 domains), saving **1.8–2.0 s** mean lead time (**1.1 s** on spoken $\tau^2$-bench).
- **`[INJECT]` `[TIMING]` Stream RAG: Instant and Accurate Spoken Dialogue Systems with Streaming Tool Usage** (`arXiv:2510.02044`, Oct 2025 / **ICML 2026** — Siddhant Arora et al., Meta & CMU) — Predicts/executes RAG mid-speech in parallel blocks (`AudioCRAG`); Qwen2.5-7B QA **11.1% $\rightarrow$ 34.2%**, latency **-17% to -57%**.
- **`[INJECT]` `[TIMING]` STITCH** (`arXiv:2507.15375`, Jul 2025 — Chiang et al.) & **Mini-Omni-Reasoner** (`arXiv:2508.15827`, Aug 2025 — Xie et al.) — Interleaves silent reasoning chunks inside audio playout windows.

---

### Area 2: Prosody, Emotion & Delivery Control `[PROSODY]`

- **`[PROSODY]` SteerDuplex: Steerable Duplex Speech Dialogue Models** (`arXiv:2609.12623`, Sept 2026 — Utkarsh Tyagi et al., Scale AI & UMD).
  - *Mechanism:* Prefix natural-language steering instructions in Inner Monologue with both audio channels muted (`SteerDuplex-SFT`), refined via 2-stage **RLVR** (programmatic waveform timing checks + semantic/acoustic judge). Introduces **SteerBench**.
  - *Key Numbers:* SteerBench Audio APR **65.10%** ($\pm 1.13$) vs. **20.55%** (Moshi) and **16.44%** (PersonaPlex); interruption response **72.5% $\rightarrow$ 82.5%**; false pause barge-ins **26.5% $\rightarrow$ 9.0%**.
- **`[PROSODY]` Text Dominance in Paralinguistic Conflict: Tracing Suppression Through Audio LLM Circuits** (`arXiv:2610.25599`, Oct 2026 — Ankur Banerjee et al.).
  - *Finding:* Intermediate text relay tokens override intact acoustic cues **78% of the time (86% non-sarcasm)** across 6 Audio LLMs.
- **`[PROSODY]` Do Audio LLMs Listen or Read? (VoxParadox)** (`arXiv:2605.27772`, May 2026 / **ICML 2026** — Jiacheng Pang et al., USC) — 2,000 adversarial paralinguistic conflict examples mitigated via DPO.
- **`[PROSODY]` Steering Follows Geometry, Not Labels: Emotion Directions in a Full-Duplex Speech Model** (`arXiv:2610.08887`, Oct 2026 — Pulak Kuli) — *Sadness* steers linearly in Moshi's residual stream, **but high-arousal emotions (*happy, angry, surprise*) collapse onto one shared direction**.
- **`[PROSODY]` Style Amnesia** (`arXiv:2512.23578`, Dec 2025 / **ACL 2026**) — Text-only paralinguistic style instructions decay within a few turns in speech LLMs.
- **`[PROSODY]` ProsodyLM** (`arXiv:2507.20091`, Jul 2025 — Kaizhi Qian et al.) — Interleaves word-level discrete pitch/energy/duration tokens with text for LLM stress and contrastive focus control.
- **`[PROSODY]` Prosodic Boundary-Aware Streaming Generation for LLM-Based TTS** (`arXiv:2603.06444`, Mar 2026 — Changsong Liu et al.) — Prosodic-boundary lookahead windows + early-stop tokens preventing flat prosody on streaming LLM chunks.
- **`[PROSODY]` StreamAlign** (`arXiv:2609.09719`, Sept 2026 / **EMNLP 2026**), **PALLM** (`arXiv:2603.15981`, Mar 2026, Meta — affective CoT + multi-task RL), **PilotTTS** (`arXiv:2605.27258`, May 2026, Alibaba — 11 emotions + 4 paralinguistic tags), **ParaStyleTTS** (`arXiv:2510.18308`, Oct 2025).
- **`[BENCH]` `[PROSODY]` Multi-Dimensional Prosody Judgment For Live Streaming Speech Synthesis (`Live-ProsodyJudge` / `D-LPJ`)** (`arXiv:2609.20124`, Sept 2026 — Zifan Guan et al., CUHK-SZ & Alibaba).
  - *Mechanism & Numbers:* Span-local GRPO on `Qwen3-Omni` eliminating verdict coupling; **85.29% human top-3 agreement** scoring emotion, intonation, and energy independently. Runs locally on our rig as an automated reward/Pareto judge.

---

### Area 3: Injection Timing Policies, Speculation & Silence `[TIMING]`

- **`[TIMING]` ConvFill: Thinking While Speaking** (`arXiv:2511.07397`, Nov 2025 — Srinivas et al., UW) — Tiny local Talker (135M–1.7B, 290,571 infill pairs) voices grounded conversational infill at ms latency while cloud Reasoner streams knowledge (within **6.3%** of frontier accuracy).
- **`[TIMING]` Mind-Paced Speaking (MPS) / Step-Audio R1.1** (`arXiv:2510.09592`, Oct 2025, StepFun) — Dual-brain *Formulation* (continuous CoT) + *Articulation* (reads partial CoT) achieving **92.8%** Spoken-MQA & **82.5** URO-Bench at zero-latency config.
- **`[TIMING]` Spoken Language Models that Think Aloud** (`arXiv:2609.26488`, Sept 2026 / SLT — Ao et al., CUHK-SZ & Meta) — Thinker emits `<TA_trigger>` at reasoning milestones; 0.5B Talker speaks 1-sentence updates; Dynamic Balance cancels pending speech when final answer completes.
- **`[TIMING]` InterRS** (`arXiv:2605.20946`, May 2026 — Du et al.) & **AdaptDuplex** (`arXiv:2609.29217`, Sept 2026 — Zhou et al.) — Interleaved CoT via TA-Balance RL (`InterRS`); canonical `Listen/Speak/Wait/Dual` window protocol + training-free logit bias + bounded text-lead (`AdaptDuplex`, SOTA on FDB-v1/v1.5).
- **`[TIMING]` Can Speech LLMs Think while Listening?** (`arXiv:2510.07497`, Oct 2025 — Shih et al.) — Text-monologue CoT triggered pre-EOT via entropy completeness $\zeta$ + DPO over `(latency, accuracy)`: **70% latency reduction at 0% accuracy loss**.
- **`[TIMING]` Endpoint Anticipation (EPA)** (`arXiv:2606.13450`, Jun 2026 / **Interspeech 2026** — Udupa et al.) — Forecasts endpoints up to **2.56 s** ahead; **-505 ms** latency in Kyutai *Unmute* at **28.4%** speculative compute overhead.
- **`[TIMING]` PredGen** (`arXiv:2506.15556`, Jun 2025 — Li & Grover, UCLA) & **SpecASR** (`arXiv:2507.18181`, Jul 2025 — Wei et al.) — Input-time speculative LLM+TTS (**~2× TTFA speedup**) and audio-conditioned speculative ASR (**3.04×–3.79× speedup**, 0 WER loss).
- **`[TIMING]` Chronological Thinking** (`arXiv:2510.05150`, Oct 2025 / **SIGDIAL 2026** — Wu et al.) & **Wait-Token Loss Downweighting (`CF-Duplex` vs. `XA-Duplex`)** (`arXiv:2605.10199`, May 2026 — Lu et al.) — Incremental listening updates (`2510.05150`); wait-token loss `0.001` unlocks barge-in and maps Channel Fusion vs. Cross-Attention tradeoffs (`2605.10199`).
- **`[TIMING]` Instruct-FD** (`arXiv:2607.20460`, Jul 2026 — Tang et al., Boson AI) — Benchmarks instruction-conditioned silence/interruption policies across 6 SOTA duplex models; top SOTA achieves only **64.4% Instruction Adherence**.

---

### Area 4: Backchannels, Fillers & Psycholinguistic Tricks `[BACKCHANNEL]` `[PSYCH]`

#### AI Systems (2024–2026)
- **`[BACKCHANNEL]` Controlling Backchannels in Streamable Full-Duplex Models** (`arXiv:2609.29418`, Sept 2026 — Züfle et al.) — Lightweight probe on frozen PersonaPlex (7B) / F-Actor (1B) hidden states decoupling timing ($p_t > \tau$) from force-decoded backchannel emission + return to listen.
- **`[BACKCHANNEL]` DuplexPO** (`arXiv:2607.07148`, Jul 2026 / NeurIPS — Li et al.) — Factorized Conversational Dynamics Reward (FCDR) + KL-anchored GRPO preserving LLM intelligence alongside duplex dynamics.
- **`[BACKCHANNEL]` `[PSYCH]` Speech LLMs That Breathe** (`arXiv:2610.25942`, Oct 2026) — 13 non-verbal vocalization (NVV) classes trained via SFT + NVV-aware GRPO for organic respiratory placement.
- **`[BACKCHANNEL]` `[PSYCH]` Low-Latency Turn-Taking via Context-Aware Preface Generation** (`arXiv:2607.23204`, Jul 2026 / **ICMI 2026** — Okafuji et al.) — Proves canned fillers degrade multi-turn naturalness; pairs Intent Readiness Detector + semantic micro-preface + VAP onset.
- **`[PSYCH]` Mitigating Response Delays in Free-Form Conversations (4-Second QoE Cliff)** (`arXiv:2507.22352`, Jul 2025 / **CUI '25**) — Proves sharp **4.0 s QoE collapse** for unmasked LLM waits; validates *uh/um*/preface + gaze shifts across 2–4 s delays.
- **`[BACKCHANNEL]` SALMONN-omni** (`arXiv:2505.17060`, May 2025 — Yu et al.) — Codec-free `<think>` transition token ignoring benign user backchannels without false halting.
- **`[BACKCHANNEL]` Foundational & Tag Engines:** **dGSLM** (`arXiv:2203.16502`), **Moshi** (`arXiv:2410.00037`), **LSLM** (`arXiv:2408.02622`), **Freeze-Omni** (`arXiv:2411.00774`), **Mini-Omni2** (`arXiv:2410.11190`), **GLM-4-Voice** (`arXiv:2412.02612`), **Step-Audio-EditX** (`arXiv:2511.03601`), **CosyVoice 2** (`arXiv:2412.10117`), **Fish Audio S2** (`arXiv:2603.08823`), **Spontaneous Style LM-TTS** (`arXiv:2407.13509`), **DisfluencySpeech** (`arXiv:2406.08820`), **Human Latency Conversational Turns** (`arXiv:2404.16053`).
- **`[BENCH]` Duplex Architecture Taxonomy (L0–L3)** (`arXiv:2606.19453`, EMNLP 2026).

#### Psycholinguistic & Conversation-Analytic Foundations `[PSYCH]`
- **Torreira, Bögels, & Levinson (2015)** — *"Breathing for answering: the time course of response planning in conversation"* (*Frontiers in Psychology*). Short answers launch on residual air (`~100 ms`); complex answers trigger an **audible in-breath at ~15 ms**, shifting modal onset to **~576 ms** (paired with Levinson & Torreira 2015: 100–250 ms turn gaps vs. 600–1,500+ ms planning).
- **Clark & Fox Tree (2002)** — *"Using uh and um in spontaneous speaking"* (*Cognition*) & **Fox Tree (2001)** — `uh` signals minor delay (200–500 ms) and accelerates listener target-word recognition; prolonged `um` signals major delay (600–2,000+ ms) and locks the floor across pauses.
- **Betz, Wagner, & Voße (2016–2023)** — Hesitation vowel/sonorant lengthening (`1.5×–3.0×`) adds 200–600 ms without listener error perception; **Arnold et al. (2004, *Psych. Science*)** — *"theee, uh..."* shifts listener attention toward high-surprisal referents within 200 ms.
- **Heritage (2015)** — *"Well-prefaced turns"* (*J. Pragmatics*) — procedural alert that upcoming content is nuanced/non-straightforward (zero polarity commitment).
- **Levelt (1983, *Cognition*)**, **Clift (2001)**, & **Schegloff (2013)** — Same-turn self-repair syntax (`[Reparandum] + [Glottal Cutoff] + [Typed Editing Pivot] + [Alteration]`); turn-internal *"actually"* explicitly revokes an invalidated trajectory.

---

### Area 5: Turn-Taking & Endpointing with External Brains `[VAD-TURN]`

- **`[VAD-TURN]` FD-VAD** (`arXiv:2609.35791`, Sept 2026 — Mathur & Manocha) — WavLM-base-plus + MLP + `Qwen2.5-0.5B` LoRA (~10M trainable), 2.56 s / 320 ms stride (~46 ms/window); **0.853 EOT recall @ $\text{FPR} \le 0.10$** on TurnBench dev (#1 qualifying), **0.965 acc / 0.6% false-interruption** on Smart Turn test.
- **`[VAD-TURN]` JEV-VAD** (`arXiv:2611.15362`, Nov 2026 — Liang et al.) — Pruned `Qwen3-ASR-0.6B` (7 shallow blocks, -42.41% params) + 1,025-param scalar head; **16.31%** EN / **19.09%** 14-lang `cut@300ms` on `eot-bench` (`lat@5%cut` = **772 ms**).
- **`[VAD-TURN]` VoxTurn & ShadowMe** (`arXiv:2610.21150`, Oct 2026 — Yang Xiao) — **VoxTurn (~0.8B)** solves EOT, hold/resume, backchannel vs. barge-in, and non-speech in **8.3 ms GPU** (`11.5%` EN `cut@300ms`); **ShadowMe (~2.1B)** adds `ReDimNet-B3` 10 s speaker enrollment to block bystander speech (`10.4%` EN `cut@300ms`).
- **`[VAD-TURN]` `turn-1-mini` v1 & v2** (p99lab, Oct 2026, `GitHub/HF-only` Apache-2.0) — **5.3M** causal audio-only ONNX (**1.3 ms** CPU); v2 cuts median EOT lag 595 ms $\rightarrow$ **210 ms** (**92.2% EOT recall / 3.8% FPR** MultiPartyTurnBench; **97.5% / 7.5%** v1 TurnBench).
- **`[VAD-TURN]` Cue v5 / Cue Tiny** (`IOTEverythin/cue-v5`, `GitHub/HF-only` 2026) — Whisper-small + controller (51.3 MB / 6.2M Tiny) reading user+agent audio every 160 ms on CPU; **61.4%** real-dialogue interruption recall.
- **`[VAD-TURN]` Smart Turn v3 / v3.2** (8 MB INT8 ONNX, 12–65 ms CPU), **LiveKit Turn Detector v1.1** (`Qwen2.5-0.5B` INT8 ONNX, 50–160 ms CPU), **Krisp Turn-Taking v3** (6.1M, 15 ms algorithmic lag), **Phoenix-VAD** (`arXiv:2509.20410`, 32B — superseded).
- **`[VAD-TURN]` llmovoice** (`arXiv:2609.04288`, Sept 2026 / SOSP), **Speculative Tool Execution** (`arXiv:2610.07641`, Oct 2026), **ModeratorLM** (`arXiv:2606.13544`, Jun 2026), **Evaluating Real-Time Voice Agents Survey** (`arXiv:2609.30798`, Sept 2026).

---

### Area 6: Evaluation Benchmarks & Metrics `[BENCH]`

- **Full-Duplex-Bench Suite:** **v1** (`arXiv:2503.04721`), **v1.5** (`arXiv:2507.23159` — overlap Continuation vs. interruption), **v2** (`arXiv:2510.07838` — automated Fast/Slow examiner), **v3** (`arXiv:2604.04847` — real human disfluent audio + multi-step tool chains; Pass@1, Tool Sel, Arg Acc, Resp Qual `[0,1]`).
- **People Making Conversation** (`arXiv:2610.12802`, Oct 2026, NeurIPS Workshop — Bastani & Modarressi) — 427 pauses + 482 turn ends; audio recall **17–22%** (Opus judge) / **12–15%** (word match) vs. **41–60% / 19–26%** text-history.
- **TurnBench** (`arXiv:2608.25218`, Aug 2026 — 22.9h blind test `mundo-ai/turn-benchmark-test`), **Duplex-MPE** (`arXiv:2609.31948`, Sept 2026 — 2,000 multi-party pairs), **EOT-bench** (`livekit/eot-bench`, 14 langs), **Service-Duplex-Bench** (`arXiv:2602.06053`), **SteerBench** (`arXiv:2609.12623` — 390 prompts / 1,067 rubrics), **Talking Turns** (`arXiv:2503.01174`), **VoiceBench** (`arXiv:2410.17196`), **URO-Bench** (`arXiv:2502.17810`).
- **New Late-2026 Benchmarks (Essential Additions):**
  - **DuplexSpeechBench-Document Grounding (`DSB-DG`)** (`arXiv:2610.00316`, Oct 2026) — 1,636 adversarial QA pairs across 5 context tiers; measures Grounding Accuracy (**GA**), Hallucination Rate (**HR**), and **Grounding Decay Score (GDS)**.
  - **DuplexSpeechBench-IFEval (`DSB-IFEval`)** (`arXiv:2609.03423`, Sept 2026) — 1,038 cases across 8 roles; deterministic floor **IAS** + **PAS**.
  - **InteractionBench** (`arXiv:2611.02430`, Nov 2026 — AveraLabs) — 221 items scoring Timing, Task Accuracy, Whisper/Volume, and >20-Turn Groundedness (**14–35%** Moshi/PersonaPlex vs. **67–88%** commercial).
  - **SimIF-Bench / FDIF-Bench** (`arXiv:2610.12201`, Oct 2026) — Mid-conversation Actor–Director steering adherence.
  - **Joi-Bench-Task** (`arXiv:2611.12118`, Nov 2026, Tencent) — Post-interruption tracking of **heard vs. unread portions of a tool result**.
  - **EVA-Bench** (`arXiv:2605.13841`, EMNLP 2026 Findings), **WavBench** (`arXiv:2602.12135` — colloquial listenability vs. markdown reading), **$\mu$-Bench** (`arXiv:2611.34920`), **MTR-DuplexBench** (`arXiv:2511.10262`), **HumDial Challenge** (`arXiv:2601.05564`, `2604.21406`, `2604.11594`).

---

### Area 7: Hallucination & Grounding in Duplex Speech Models `[GROUNDING]`

- **Full-Duplex Speech Models Take the Floor When Asked, Not When Needed** (`arXiv:2609.19596`, Sept 2026 — Peng et al.) — Speech-onset rate on false facts is just **0.07** (below Neutral `0.10`); only **14–15%** challenge false facts even after 10 s of silence.
- **Diagnosing and Mitigating Long-Session Degradation in Full-Duplex Speech Models** (`arXiv:2610.34991`, Oct 2026) — Diagnoses >10-min collapse (FTO, timeouts, WER/voice drift) and introduces **Two-Resolution Context (TRC)** KV gist compression (**>90% KV reduction**) + Privileged-Context Self-Distillation LoRA.
- **S2SBench** (`arXiv:2505.14438`), **Catastrophic Forgetting Mitigation** (`arXiv:2505.17496`, Interspeech 2025 — text replay beats merging), & **TextPro-SLM** (`arXiv:2605.05927` — hidden-state Euclidean magnitude divergence).
- **VoiceMem** (`arXiv:2608.26005`, Aug 2026 — Xie et al.) — Parallel factual "Left Brain" + affective "Right Brain" retrieval in **134 ms** (`ChatMem-400K`).
- **LOGIC: Beyond Prompting: Efficient and Robust Contextual Biasing for Speech LLMs via Logit-Space Integration** (`arXiv:2601.15397`, Jan 2026) — Prefix-tree (**Trie**) logit biasing at the decoding layer for exact rare-entity/number accuracy without prompt-stuffing.

---

### Area 8: Adjacent Approaches Reframing the Problem `[ADJACENT]`

- **An LLM Is All You Need: Data-Efficient Adaptation to Full-Duplex, Word-Level Spoken Dialogue** (`arXiv:2611.14774`, Nov 2026 — Chen et al., AveraLabs) — Freezes `Qwen3-Omni-30B-A3B` + trains **97.4M adapter + 17 timing tokens** (30.5 B200 GPU-hrs) + Moshi-style token-only Talker; hits **0.170 Pause TOR** (#1), **0.073/s Backchannel Freq**, `~53%` >20-turn InteractionBench groundedness, **0.44 s** turn latency (~42% fast barge-in). *Constraint:* requires synchronous 80 ms Brain ticks (cannot wrap multi-second CoT/tool loops).
- **Local or Escalate? Post-Training Expert Routing** (`arXiv:2611.01639`, Nov 2026 — He et al.) — Logistic failure-readout gate on frozen duplex hidden states at the listen-to-speak boundary (**+27.1 pts** accuracy, **-31.5%** server TTFA).
- **SteerablePlex** (`arXiv:2610.12201`, Oct 2026 — Zheng et al.) — Async LLM *Director* + PersonaPlex *Actor* steered via **GDPO** RL (`SimIF-Bench`).
- **Realtime-Venus** (`arXiv:2609.13814`, Sept 2026 — Ant Group & Tsinghua) — 9B duplex frontend + `Realtime-Venus-Harness` async delegation onto shared causal timeline (**75%** interruption response, **86–97%** FDB-v1.5 continuation).
- **Delayed Streams Modeling (DSM)** (`arXiv:2509.08753`, Sept 2025, Kyutai) & **Hibiki** (`arXiv:2502.03382`) — Teacher-forcing Inner Monologue turns Moshi into a near-verbatim streaming neural voicer.
- **Thinker–Talker & New Foundations:** **Qwen2.5-Omni** (`arXiv:2503.20215`), **Qwen3-Omni** (`arXiv:2509.17765`), **MiMo-Audio** (`arXiv:2512.23808`), **PRIME-Speech** (`arXiv:2606.30944`), **F-Actor** (`arXiv:2601.11329`, ACL Findings), **MiniCPM-o 4.5** (`arXiv:2604.27393`), **VITA-1.5** (`arXiv:2501.01957`), **Baichuan-Omni-1.5** (`arXiv:2501.15368`), **Fun-Audio-Chat** (`arXiv:2512.20156`), **Voila** (`arXiv:2505.02707`), **FLM-Audio** (`arXiv:2509.02521`), **FlexDuo** (`arXiv:2502.13472`), **VoxServe** (`arXiv:2602.00269` — urgency-lane audio/LLM GPU scheduler).

---

## 4. Master Benchmark Reference Table

| Benchmark | ID & Date | Scope | Key Sub-Metrics & Scales | Open Gap Not Covered |
|---|---|---|---|---|
| **Full-Duplex-Bench v1 / v1.5 / v2 / v3** | `2503.04721`, `2507.23159`, `2510.07838`, `2604.04847` | Pause, backchannel, overlap, multi-turn examiner, disfluent tool chains | TOR, Turn Latency (s), Int Rating (`0–5`), Pass@1, Tool Sel, Arg Acc, Resp Qual (`[0,1]`) | Isolating Brain vs. Voice drops; Brain-injected prosody |
| **TurnBench** | `arXiv:2608.25218` (Aug 2026) | 22.9h blind dual-channel turn-taking | EOT & INT Recall, FPR ($\le 0.10$), p50 Detection Latency (ms) | No semantic/content fidelity |
| **EOT-bench** | `livekit/eot-bench` (2026) | 14-lang real human-agent EOT vs. hold | `cut@300ms`, `cut@600ms`, `lat@5%cut` | Audio-only EOT |
| **SteerBench** | `arXiv:2609.12623` (Sept 2026) | 390 prompts / 1,067 audio+text rubrics | Audio APR (`%`), Source-Clean Int Rate, Pause Barge-in Rate | Tests *user-spoken* style requests, not hidden Brain tags |
| **DSB-DG & DSB-IFEval** | `2610.00316`, `2609.03423` (2026) | 1,636 doc-grounded QA; 1,038 floor-instruction cases | Grounding Acc, Hallucination Rate, Grounding Decay (`GDS`), IAS, PAS | Does not isolate injected-span prosody |
| **InteractionBench** | `arXiv:2611.02430` (Nov 2026) | 221 items, >20-turn groundedness, whisper/vol | Timing, Task Acc, Whisper/Vol Control, >20-turn Groundedness (`%`) | No procedural nonce entity-WER |
| **Joi-Bench-Task** | `arXiv:2611.12118` (Nov 2026) | Interruption & request-change coordination | Execution Responsiveness, Unread Tool Resumption | Lacks prosodic seam continuity metrics |
| **SimIF-Bench / FDIF-Bench** | `arXiv:2610.12201` (Oct 2026) | Live Actor–Director mid-call steering | Topic Adherence, Multi-Stage Goal Completion | Text-only Director directives |
| **People Making Conversation** | `arXiv:2610.12802` (Oct 2026) | 427 pauses + 482 turn ends (Seamless) | Pause silence compliance, 30–120 s recall (Opus vs. word match) | Diagnostic only |
| **Live-ProsodyJudge (`D-LPJ`)** | `arXiv:2609.20124` (Sept 2026) | Streaming TTS prosody judge (`Qwen3-Omni`) | Independent Emotion, Intonation, Energy (85.29% human top-3) | Local automated judge ready for Arcuate |
| **WavBench** & **EVA-Bench** | `2602.12135`, `2605.13841` | Colloquial listenability; 213 enterprise tasks | `Basic` oralization vs. markdown; EVA-A / EVA-X | End-to-end only |
| **`InjectFidelity-Bench` (Proposed)** | *Project Arcuate P8* | **Isolated Brain-to-Voice channel** | **Procedural Nonce `Span-EM` & `Entity-WER`, `Seam-F0/E`, `D-LPJ`, `Ledger-F1`** | **Fills the open Brain-to-Voice isolation gap** |

---

## 5. Open-Weight Component Watchlist (24 GB RTX 3090 Viability)

### 5.1 GPU 0 ("The Brain") — `Qwen4-35B-A3B` + `Strata` + `Hermes Agent`
- **Active Engine on Rig:** **`Strata` (`Niko1221` MIT)** serving `Qwen4-35B-A3B-UD-IQ4_XS-trunk40` (`--ple-io ram`, `--kv int8`, `--max-context 221184`, `--expert-cache 10240`, `--mtp --spec 4`) at **190.2–216.8 tok/s decode** and **2,120–2,412 tok/s prefill** (`23.5 GiB` GPU 0, `29 GiB` free DDR5 RAM), paired with **`NousResearch/hermes-agent`** on Ryzen 9 9950X CPU (`0 MB` VRAM).
- **Fallbacks:** `llama.cpp` (`UD-IQ4_XS`, 85–135 tok/s), `ExLlamaV3` (`EXL3 3.75–4.0 bpw`, 95–130 tok/s), `vLLM` (AWQ-Marlin, 90–125 tok/s).

### 5.2 GPU 1 ("Voice & Ears") — Duplex & Expressive Speech Candidates
- **Full-Duplex 7B S2S (`12.5 Hz`, `1.1 kbps` 8-CB Mimi):** `DuetaSpan-7B` (`mindlogicinc/context-spanning-7b`, ~17.6–19.5 GB BF16), `PersonaPlex-7B` (`nvidia/personaplex-7b-v1`, ~17.5–19.2 GB BF16), `SteerDuplex-7B` (`arXiv:2609.12623`, 65.10% SteerBench), `Moshi-7B` (`kyutai/moshiko-pytorch-bf16`).
- **Expressive Streaming TTS / Mouth (`<12 GB` on 3090):** `Sesame CSM-1B` (32-CB `4.4 kbps` Mimi, ~4–6 GB), `CosyVoice 3` (`arXiv:2505.17589`, ~150 ms bi-streaming, ~6–10 GB), `Qwen3-TTS` (`arXiv:2601.15621`, ~200 ms `Code2Wav`, ~5–8 GB), `Orpheus-3B` (SNAC, ~6–8 GB FP8), `Higgs Audio v2` (3B, 75.7% emotion win rate, ~12–16 GB INT8), `Fish OpenAudio S1-mini` (~3–5 GB), `Chatterbox-Flash` (`arXiv:2605.30748`, continuous `emotion_exaggeration`, ~2–7 GB), `IndexTTS 2.5` (`arXiv:2601.03888`, exact duration control, ~6–10 GB), `Spark-TTS` (`arXiv:2503.01710`, numeric pitch/rate tokens, ~3–4 GB), `VibeVoice` (`arXiv:2508.19205`), `LFM2-Audio-1.5B` (`arXiv:2511.23404`, ~3–5 GB).
- **Streaming ASR & Semantic VAD (GPU 1 + CPU):** `nvidia/parakeet-tdt-0.6b-v3` (~2.0 GB, 18–35 ms), `kyutai/stt-1b-en_fr` (~2.2 GB, shares Mimi tokens), `p99lab/turn-1-mini v2` (**0 GB VRAM**, 22 MB CPU, 1.3 ms), `VoxTurn` (0.8B, 8.3 ms GPU), `FD-VAD` (`arXiv:2609.35791`), `JEV-VAD` (`arXiv:2611.15362`).

### 5.3 GPU 2 (Future 3rd RTX 3090) — Real-Time Video Avatars ($\ge 25\text{ FPS}$ on `SM86`)
- **Viable ($\ge 25\text{ FPS}$ on 1× 3090):** **`Ditto`** (`antgroup/ditto-talkinghead`, 35–55+ FPS TRT, ~6.5–9 GB, explicit emotion+gaze), **`FasterLivePortrait + MuseTalk 1.5`** (35–60 FPS, ~11 GB combined, 80 ms lookahead), **`FLOAT`** (`arXiv` ICCV 2025, 25–38 FPS, ~8.5–11.5 GB).
- **Sub-Real-Time on 1× 3090 (<25 FPS):** `Sonic` (14–24 FPS), `Hallo-Live` (8–15 FPS), `EchoMimic v3` (10–18 FPS), `CausVid/LiveAvatar` 1.3B–14B (9–16 FPS), `Wan2.2-S2V-14B` (<1.2 FPS).

---

## 6. Ongoing arXiv Watch Queries & Tracked Labs

- **Weekly arXiv / Semantic Scholar Queries:**
  1. `("full-duplex" OR "full duplex") AND ("speech" OR "dialogue") AND ("external" OR "RAG" OR "tool" OR "LLM")`
  2. `("Moshi" OR "PersonaPlex" OR "Mimi") AND ("prosody" OR "steer" OR "emotion" OR "injection" OR "KV")`
  3. `("speak while thinking" OR "think while listening" OR "turn-taking" OR "backchannel") AND ("latency" OR "speculative" OR "endpoint")`
  4. `("talking head" OR "audio-driven avatar") AND ("real-time" OR "TensorRT" OR "3090" OR "streaming")`
- **Priority Labs & Authors to Track:** Kyutai (Défossez, Zeghidour, Chien), NVIDIA ADLR (Roy, Balam, Hu), Mindlogic (Go, Kim), Sakana AI (Kuroki, Tang), NTU / Hung-yi Lee (Full-Duplex-Bench series), UMD / Scale AI (Manocha, Mathur, Tyagi), AveraLabs (Chen, He), AI Singapore / NTU (Chng, Peng), CUHK-SZ / Alibaba (Wu, Guan), Züfle et al., Zheng et al. (SteerablePlex).

---

## 7. Platonic Representation Alignment & Closed-Form Cross-Model Transfer (Nov–Dec 2026)

> [!NOTE]
> These four works underpin Project Arcuate's **Proposals 9 & 10** in [PLATONIC_BRIDGE_ARCUATE.md](../docs/PLATONIC_BRIDGE_ARCUATE.md), replacing lossy UTF-8 `<oral>` serialization and catastrophic-forgetting SGD LoRA with semi-orthogonal Procrustes keys (`512` bytes/concept) and closed-form Woodbury null-space weight imprinting.

- **`[ADJACENT]` `[PROSODY]` The Platonic Representation Hypothesis** (Minyoung Huh, Brian Cheung, Tongzhou Wang, Phillip Isola — MIT, **ICML 2024**).
  - *Core Thesis:* Neural networks trained with different architectures, objectives, and modalities converge toward a shared statistical model of reality as scale increases, implying cross-model representations differ primarily by an invertible linear/orthogonal gauge transformation.
  - *Arcuate Takeaway:* Theoretical foundation justifying direct Brain-to-Voice-to-Avatar latent transport across heterogeneous models (`Qwen4-35B-A3B` $\leftrightarrow$ `Qwen3-TTS-1.7B` / `DuetaSpan-7B` $\leftrightarrow$ GPU 2 avatars).

- **`[ADJACENT]` `[INJECT]` Plato's Key** ([Cheng, Liu, Sul, Baig, Yau & Ré](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) — Stanford Hazy Research, **Nov 25, 2026**).
  - *Mechanism:* Aligns hidden concept spaces across distinct models using **orthogonal Procrustes rotation ($R = UV^\top$) plus a single global scalar scale ($\alpha$)** fit on paired anchor concepts, with dimensionality reduction to `256` principal components (`256`-PC = `512` bytes/concept in `bfloat16`).
  - *Key Numbers:* **41%** cross-model concept transfer vs. **55%** self-swap ceiling; **99%** transitive chaining accuracy ($A \to B \to C$); **74%** concept transfer retained at **`256`-PC**; **18%** "dark memory" unlock of latent factual knowledge; **mKNN `4.5%` caveat** (low local mutual $k$-NN neighborhood overlap substantially underestimates true global orthogonal transferability).
  - *Arcuate Takeaway:* Direct mathematical blueprint for **Proposal 9 (`Platonic-Key`)**—streaming a `512`-byte `platonic_key_bf16[256]` sideband from `Strata` (`Qwen4-35B-A3B`) to `Qwen3-TTS-1.7B`, `DuetaSpan-7B`, and `ShmAvatarBus v2`.

- **`[ADJACENT]` `[PROSODY]` `[GROUNDING]` Plato's Imprint** (Nick Vernij — Divergent Labs, **Nov 30, 2026**).
  - *Mechanism:* Extends cross-model alignment from static single-layer snapshots to **20%–80% depth residual trajectories**, diagnoses Position-0 BOS attention-sink spectral collapse, and introduces **Sequential Woodbury Null-Space Imprinting** to write target updates into MLP output weights orthogonal to a background anchor subspace.
  - *Key Numbers:* **20%–80% depth trajectory alignment** delivers an **`8×` jump** over single-layer patching; unanchored Position-0 BOS sink exhibits **`PR = 1.01`** and **`CKA = 0.037`**, jumping to **`CKA = 0.844`** via an explicit `"\n"` delimiter prefix or **Spectrally Whitened Procrustes**; Sequential Woodbury Null-Space Imprinting executes in **`< 1 ms`/layer** while preserving **`95%–97%`** of unrelated model capabilities.
  - *Arcuate Takeaway:* Explains why Sprint 3's terminal `layers[30..31]` SGD LoRA on `TEXT_PAD`-only frames broke `Entity-WER` (`0.1050` $\rightarrow$ `0.4367`) while expanding `F0 IQR` (`27.9 Hz`), and directly drives **Proposal 10 (`Woodbury Speech Imprint`)** on `DuetaSpan-7B`'s `layer.gating.linear_out.weight` (`[4096, 11264]`, `lam=10.0`).

- **`[ADJACENT]` Early Vision Cross-Modal Evidence (`Krea-2` $\rightarrow$ `Qwen3.5 Vision`)** (Nov 2026).
  - *Mechanism & Numbers:* Maps representations from **`Krea-2 12B` layer 10** to **`Qwen3.5` vision layer 6** via a **single orthogonal rotation + global scale**, achieving **`68%` unseen image match** across distinct model families and training regimes.
  - *Arcuate Takeaway:* Confirms single orthogonal+scale alignment transfers across non-text/multimodal perceptual towers—de-risking cross-modal `Brain` (`Qwen4`) $\rightarrow$ `Voice` (`Mimi`/`talker`) $\rightarrow$ `Avatar` (`ShmAvatarBus v2`) conditioning.

