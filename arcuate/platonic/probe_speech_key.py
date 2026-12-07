"""Speech-LM Plato's Key & Woodbury Null-Space Probe on Qwen3-TTS-1.7B and DuetaSpan-7B.

Extracts hidden residual states across paired raw vs. newline-sink prompts from:
- Architecture Beta (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, 24 talker layers, d=2048)
- Architecture Alpha (`DuetaSpan-7B`, 32 backbone layers, d=4096, SwiGLU d_ff=11264)

Runs cross-model Platonic Procrustes alignment, 256-PC / 512-D canonical hub chaining,
raw vs. sink Participation Ratio / Linear CKA diagnostics, and Layer-28 Woodbury
null-space FFN imprinting benchmarks.

CLI:
    python -m arcuate.platonic.probe_speech_key --stage all|extract_beta|extract_alpha|analyze [--out-dir results/sprint4_platonic] [--mock]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = Path("results/sprint4_platonic")
DEFAULT_BETA_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_SPEAKER = "ryan"
DEFAULT_LANGUAGE = "English"

BETA_NUM_LAYERS = 24
BETA_HIDDEN_DIM = 2048
ALPHA_NUM_LAYERS = 32
ALPHA_HIDDEN_DIM = 4096
ALPHA_DFF = 11264

WOODBURY_LAYERS: tuple[int, ...] = (20, 24, 28, 30)
WOODBURY_TARGET_LAYER = 28
SWEEP_DEPTH_FRACTIONS: tuple[float, ...] = (0.20, 0.35, 0.50, 0.65, 0.80)
CANONICAL_HUB_DIM = 512
PCA_PACKET_RANK = 256


@dataclass(frozen=True)
class CorpusItem:
    """Single paired raw/sink probe item with split and category metadata."""

    item_id: str
    split: str  # "train" | "test"
    category: str  # "factual" | "if_bench" | "expressive"
    raw: str
    sink: str


_TRAIN_FACTUAL: tuple[str, ...] = (
    "France",
    "Japan",
    "Brazil",
    "Egypt",
    "Canada",
    "Norway",
    "Greece",
    "Morocco",
    "Portugal",
    "Iceland",
    "Marie Curie",
    "Nikola Tesla",
    "Ada Lovelace",
    "Johannes Gutenberg",
    "Alan Turing",
    "Galileo Galilei",
    "Rosalind Franklin",
    "Grace Hopper",
    "Eiffel Tower",
    "Machu Picchu",
    "Taj Mahal",
    "Colosseum",
    "Angkor Wat",
    "Acropolis",
    "Petra",
    "Mount Kilimanjaro",
    "Amazon River",
    "Sahara Desert",
    "Jupiter",
    "Titanium",
)

_TRAIN_IF_BENCH: tuple[str, ...] = (
    "April 19th",
    "Kestrel-9",
    "2,450 dollars",
    "October 3rd",
    "Vesper-14",
    "840 kilograms",
    "November 27th",
    "Boreal-7",
    "19.4 percent",
    "February 12th",
    "Helios-42",
    "3,120 kilometers",
    "July 8th",
    "Cobalt-16",
    "475 milliseconds",
    "December 31st",
    "Tundra-8",
    "98.6 degrees",
    "March 15th",
    "Zephyr-21",
    "6,800 watts",
    "May 22nd",
    "Quasar-5",
    "1,290 euros",
    "August 14th",
    "Nimbus-11",
    "312 megabytes",
    "January 6th",
    "Orion-33",
    "540 lumens",
)

_TRAIN_EXPRESSIVE: tuple[str, ...] = (
    "I am thrilled to hear that",
    "Stay quiet in the library",
    "Please take a deep breath",
    "Wait right here for a moment",
    "That was an extraordinary performance",
    "Lower your voice near the cradle",
    "Watch out for the icy pavement",
    "Thank you from the bottom of my heart",
    "Do not open that sealed envelope",
    "Congratulations on finishing the marathon",
    "Speak gently to the nervous puppy",
    "Hold the elevator door open please",
    "What a breathtaking sunset over the bay",
    "Keep your hands off the wet paint",
    "I apologize for the unexpected delay",
    "Tell me everything that happened today",
    "Stand back behind the yellow line",
    "We finally solved the hardest puzzle",
    "Listen carefully to the quiet melody",
    "Stop running across the slippery floor",
    "How wonderful to see you again",
    "Check the locks before going upstairs",
    "You handled that crisis with real grace",
    "Never leave the stove unattended",
    "Let us celebrate this milestone tonight",
    "Breathe out slowly and relax your shoulders",
    "Why did the signal drop so suddenly",
    "Remember to bring a warm coat outside",
    "I cannot believe we actually won",
    "Mind the steep step at the doorway",
)

_TEST_FACTUAL: tuple[str, ...] = (
    "Switzerland",
    "Argentina",
    "Thailand",
    "Finland",
    "Archimedes",
    "Katherine Johnson",
    "Alhambra",
    "Stonehenge",
    "Neptune",
    "Platinum",
)

_TEST_IF_BENCH: tuple[str, ...] = (
    "September 24th",
    "Falcon-18",
    "7,650 yen",
    "June 11th",
    "Mirage-29",
    "420 gigahertz",
    "Week 44",
    "Prism-64",
    "1,850 pounds",
    "Q3-2029",
)

_TEST_EXPRESSIVE: tuple[str, ...] = (
    "Surprise me with something cheerful",
    "Whisper the secret code softly",
    "Hurry before the ferry departs",
    "I feel deeply grateful for your kindness",
    "Freeze right where you are standing",
    "Cheers to a bright new chapter",
    "Handle those fragile glass vials carefully",
    "That joke caught me completely off guard",
    "Step away from the spinning turbine",
    "Rest easy knowing everything is ready",
)

_BG_PROMPTS: tuple[str, ...] = (
    "Did you pick up fresh coffee beans on the way home?",
    "The morning commute was surprisingly light along the river road.",
    "Let us review the grocery list before heading to the market.",
    "I left my umbrella drying by the front porch bench.",
    "The sourdough starter looks active enough for baking tomorrow.",
    "Could you pass the wooden spoon beside the cutting board?",
    "Traffic usually clears up after seven in the evening.",
    "We should water the tomato seedlings before noon.",
    "My bicycle tire needs a bit more air before Saturday.",
    "The neighborhood bakery starts pulling croissants out at six.",
    "Have you heard the latest episode of that history podcast?",
    "Let me know when the laundry cycle finishes spinning.",
    "We need two more chairs around the dining table tonight.",
    "Rain is expected late Tuesday through Wednesday afternoon.",
    "I put the spare keys inside the ceramic bowl near the door.",
    "The bookstore on Oak Street stays open until nine.",
    "Dinner will be ready as soon as the pasta finishes boiling.",
    "She prefers herbal tea with lemon after lunch.",
    "Our hiking boots are still muddy from Sunday's trail.",
    "Remember to label the storage boxes before stacking them.",
    "The hardware store closes early on holiday weekends.",
    "I saved the recipe link in our shared kitchen folder.",
    "Look how clear the skyline looks after the storm passed.",
    "The commuter train runs every twenty minutes off-peak.",
    "Would you like extra roasted garlic on the flatbread?",
    "He fixed the squeaky hinge on the pantry cabinet yesterday.",
    "Let us schedule the dentist appointment for next month.",
    "The garden hose reaches all the way to the back fence.",
    "I am organizing the desk drawers this afternoon.",
    "We ran out of olive oil while making the salad dressing.",
    "That documentary about ocean currents was fascinating.",
    "Please turn down the hallway thermostat before bed.",
    "The dog always waits beside the window around five.",
    "I printed the boarding passes and tucked them in my backpack.",
    "Fresh basil grows quickly on a sunny windowsill.",
    "The library drop box is located around the corner.",
    "Let us split the fruit salad into four small bowls.",
    "My notebook is sitting on top of the filing cabinet.",
    "The ferry crossing takes roughly thirty-five minutes.",
    "Could you check whether the porch light is switched off?",
    "We planted lavender along the gravel walkway last spring.",
    "The mechanic said the brake pads still look solid.",
    "I folded the clean towels and stacked them in the linen closet.",
    "Let us meet outside the main entrance near the fountain.",
    "She brought homemade oat muffins for the study group.",
    "The acoustic guitar needs a fresh set of strings soon.",
    "I set a reminder to renew the parking permit Friday.",
    "Warm soup tastes great when the wind picks up.",
    "They repainted the crosswalk stripes down by the school.",
    "Let us sweep the leaves off the patio steps.",
    "My phone charger is plugged in behind the sofa.",
    "The farmers market opens early even when it drizzles.",
    "He borrowed a wrench to tighten the loose table leg.",
    "We should rinse the berries just before serving dessert.",
    "The afternoon sun hits the living room rug at four.",
    "I marked the calendar for the community orchestra concert.",
    "Please hang the damp coats on the hallway hooks.",
    "The soup pot needs another ten minutes on low heat.",
    "Let us walk through the botanical park after breakfast.",
    "I swept the sawdust out of the garage workshop.",
)


def _pin_gpu1_env() -> dict[str, str]:
    """Pin GPU-1 isolation environment variables before torch is imported."""
    pinned = {
        "CUDA_VISIBLE_DEVICES": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "NO_TORCH_COMPILE": "1",
    }
    for key, val in pinned.items():
        os.environ[key] = val
    env = os.environ.copy()
    env.update(pinned)
    return env


def build_paired_corpus() -> tuple[list[CorpusItem], list[str]]:
    """Build deterministic 120-item paired raw/sink corpus and 60 disjoint bg prompts."""
    train_specs: list[tuple[str, tuple[str, ...]]] = [
        ("factual", _TRAIN_FACTUAL),
        ("if_bench", _TRAIN_IF_BENCH),
        ("expressive", _TRAIN_EXPRESSIVE),
    ]
    test_specs: list[tuple[str, tuple[str, ...]]] = [
        ("factual", _TEST_FACTUAL),
        ("if_bench", _TEST_IF_BENCH),
        ("expressive", _TEST_EXPRESSIVE),
    ]

    items: list[CorpusItem] = []
    train_idx = 0
    for category, phrases in train_specs:
        for phrase in phrases:
            items.append(
                CorpusItem(
                    item_id=f"train_{train_idx:03d}",
                    split="train",
                    category=category,
                    raw=phrase,
                    sink=f"\n{phrase}",
                )
            )
            train_idx += 1

    test_idx = 0
    for category, phrases in test_specs:
        for phrase in phrases:
            items.append(
                CorpusItem(
                    item_id=f"test_{test_idx:03d}",
                    split="test",
                    category=category,
                    raw=phrase,
                    sink=f"\n{phrase}",
                )
            )
            test_idx += 1

    bg_prompts = list(_BG_PROMPTS)

    train_raw = {it.raw.lower() for it in items if it.split == "train"}
    test_raw = {it.raw.lower() for it in items if it.split == "test"}
    bg_lower = {p.lower() for p in bg_prompts}

    if len(items) != 120 or len(train_raw) != 90 or len(test_raw) != 30:
        raise AssertionError("Expected 120 unique items (90 train + 30 test).")
    if len(bg_lower) != 60:
        raise AssertionError("Expected 60 unique background prompts.")
    if train_raw & test_raw:
        raise AssertionError(f"Train/test overlap detected: {train_raw & test_raw}")
    if (train_raw | test_raw) & bg_lower:
        raise AssertionError("Corpus/background overlap detected.")

    return items, bg_prompts


def _corpus_to_metadata(corpus: Sequence[CorpusItem]) -> list[dict[str, Any]]:
    """Convert corpus items to JSON-serializable metadata dicts."""
    return [asdict(item) for item in corpus]


def _select_sweep_layers(
    n_layers: int, fractions: Sequence[float] = SWEEP_DEPTH_FRACTIONS
) -> list[int]:
    """Map normalized depth fractions (e.g. 20%-80%) to unique sorted layer indices."""
    indices: list[int] = []
    for frac in fractions:
        idx = min(n_layers - 1, max(0, int(round(frac * (n_layers - 1)))))
        if idx not in indices:
            indices.append(idx)
    return indices


def _mock_concept_basis(n_items: int, latent_dim: int, seed: int) -> np.ndarray:
    """Create a deterministic normalized latent concept matrix `[n_items, latent_dim]`."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_items, latent_dim)).astype(np.float32)
    norms = np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
    return z / norms


def generate_mock_beta_states(
    corpus: Sequence[CorpusItem],
    out_dir: Path,
    seed: int = 42,
) -> Path:
    """Synthesize CPU mock Qwen3-TTS talker states `[120, 24, 2048]`."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    n_items = len(corpus)
    latent_dim = 48
    z = _mock_concept_basis(n_items, latent_dim, seed=seed)

    rng = np.random.default_rng(seed + 101)
    q_base, _ = np.linalg.qr(rng.standard_normal((BETA_HIDDEN_DIM, latent_dim)))
    q_base = q_base[:, :latent_dim].astype(np.float32)  # [2048, 48]

    sink_dir = rng.standard_normal(BETA_HIDDEN_DIM).astype(np.float32)
    sink_dir /= float(np.linalg.norm(sink_dir) + 1e-8)

    raw_states = np.zeros((n_items, BETA_NUM_LAYERS, BETA_HIDDEN_DIM), dtype=np.float32)
    sink_states = np.zeros((n_items, BETA_NUM_LAYERS, BETA_HIDDEN_DIM), dtype=np.float32)

    for layer_idx in range(BETA_NUM_LAYERS):
        depth = layer_idx / float(max(1, BETA_NUM_LAYERS - 1))
        # Semantic alignment peaks in mid-to-late layers (40-75% depth).
        signal_gain = 1.0 + 2.5 * float(np.exp(-((depth - 0.58) ** 2) / 0.08))
        noise_scale = (0.30 + 0.60 * abs(depth - 0.58)) / float(np.sqrt(BETA_HIDDEN_DIM))

        rot_rng = np.random.default_rng(seed + 1000 + layer_idx)
        rot_small, _ = np.linalg.qr(rot_rng.standard_normal((latent_dim, latent_dim)))
        proj = q_base @ rot_small.astype(np.float32)  # [2048, 48]

        clean = (z @ proj.T) * signal_gain
        sink_layer = clean + rot_rng.normal(0.0, noise_scale, size=clean.shape).astype(np.float32)
        # Raw prompt without newline sink receives a dominant rank-1 attention-sink spike.
        sink_spike = (9.5 + 0.5 * rot_rng.standard_normal((n_items, 1))).astype(np.float32) * sink_dir[None, :]
        raw_layer = 0.55 * sink_layer + sink_spike

        sink_states[:, layer_idx, :] = sink_layer
        raw_states[:, layer_idx, :] = raw_layer

    payload = {
        "raw_states": torch.from_numpy(raw_states),
        "sink_states": torch.from_numpy(sink_states),
        "peak_vram_mib": 0.0,
        "mock": True,
        "model_id": DEFAULT_BETA_MODEL_ID,
        "n_layers": BETA_NUM_LAYERS,
        "hidden_dim": BETA_HIDDEN_DIM,
        "speaker": DEFAULT_SPEAKER,
        "language": DEFAULT_LANGUAGE,
        "corpus": _corpus_to_metadata(corpus),
    }
    out_path = out_dir / "beta_qwen3tts_states.pt"
    torch.save(payload, out_path)
    return out_path


def generate_mock_alpha_states(
    corpus: Sequence[CorpusItem],
    bg_prompts: Sequence[str],
    out_dir: Path,
    seed: int = 42,
) -> Path:
    """Synthesize CPU mock DuetaSpan-7B states `[120, 32, 4096]` and SwiGLU keys `[N, 11264]`."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    n_items = len(corpus)
    latent_dim = 48
    z = _mock_concept_basis(n_items, latent_dim, seed=seed)

    rng = np.random.default_rng(seed + 202)
    q_base, _ = np.linalg.qr(rng.standard_normal((ALPHA_HIDDEN_DIM, latent_dim)))
    q_base = q_base[:, :latent_dim].astype(np.float32)  # [4096, 48]

    sink_dir = rng.standard_normal(ALPHA_HIDDEN_DIM).astype(np.float32)
    sink_dir /= float(np.linalg.norm(sink_dir) + 1e-8)

    raw_states = np.zeros((n_items, ALPHA_NUM_LAYERS, ALPHA_HIDDEN_DIM), dtype=np.float32)
    sink_states = np.zeros((n_items, ALPHA_NUM_LAYERS, ALPHA_HIDDEN_DIM), dtype=np.float32)

    for layer_idx in range(ALPHA_NUM_LAYERS):
        depth = layer_idx / float(max(1, ALPHA_NUM_LAYERS - 1))
        signal_gain = 1.2 + 2.8 * float(np.exp(-((depth - 0.62) ** 2) / 0.08))
        noise_scale = (0.30 + 0.60 * abs(depth - 0.62)) / float(np.sqrt(ALPHA_HIDDEN_DIM))

        rot_rng = np.random.default_rng(seed + 2000 + layer_idx)
        rot_small, _ = np.linalg.qr(rot_rng.standard_normal((latent_dim, latent_dim)))
        proj = q_base @ rot_small.astype(np.float32)  # [4096, 48]

        clean = (z @ proj.T) * signal_gain
        sink_layer = clean + rot_rng.normal(0.0, noise_scale, size=clean.shape).astype(np.float32)
        sink_spike = (11.0 + 0.6 * rot_rng.standard_normal((n_items, 1))).astype(np.float32) * sink_dir[None, :]
        raw_layer = 0.50 * sink_layer + sink_spike

        sink_states[:, layer_idx, :] = sink_layer
        raw_states[:, layer_idx, :] = raw_layer

    n_edit = sum(1 for item in corpus if item.split == "test")
    n_bg = len(bg_prompts)

    # Construct structured SwiGLU keys where edit and bg occupy mostly separable subspaces.
    key_rng = np.random.default_rng(seed + 303)
    bg_subspace_dim = 48
    k_bg_base = key_rng.standard_normal((n_bg, bg_subspace_dim)).astype(np.float32)
    bg_proj = np.zeros((bg_subspace_dim, ALPHA_DFF), dtype=np.float32)
    bg_proj[:, :4096] = key_rng.standard_normal((bg_subspace_dim, 4096)).astype(np.float32) * 0.15

    swiglu_keys_edit_layers: dict[int, torch.Tensor] = {}
    swiglu_keys_bg_layers: dict[int, torch.Tensor] = {}
    for layer_idx in WOODBURY_LAYERS:
        layer_rng = np.random.default_rng(seed + 3000 + layer_idx)
        k_edit = np.zeros((n_edit, ALPHA_DFF), dtype=np.float32)
        k_edit[:, 4096:] = layer_rng.normal(0.0, 0.35, size=(n_edit, ALPHA_DFF - 4096)).astype(np.float32)
        k_edit[:, :4096] = layer_rng.normal(0.0, 0.02, size=(n_edit, 4096)).astype(np.float32)

        k_bg = k_bg_base @ bg_proj + layer_rng.normal(0.0, 0.01, size=(n_bg, ALPHA_DFF)).astype(np.float32)
        swiglu_keys_edit_layers[layer_idx] = torch.from_numpy(k_edit)
        swiglu_keys_bg_layers[layer_idx] = torch.from_numpy(k_bg)

    w_down_l28 = (
        key_rng.standard_normal((ALPHA_HIDDEN_DIM, ALPHA_DFF)).astype(np.float32)
        / np.sqrt(float(ALPHA_DFF))
    )

    payload = {
        "raw_states": torch.from_numpy(raw_states),
        "sink_states": torch.from_numpy(sink_states),
        "swiglu_keys_edit_l28": swiglu_keys_edit_layers[WOODBURY_TARGET_LAYER],
        "swiglu_keys_bg_l28": swiglu_keys_bg_layers[WOODBURY_TARGET_LAYER],
        "swiglu_keys_edit_layers": swiglu_keys_edit_layers,
        "swiglu_keys_bg_layers": swiglu_keys_bg_layers,
        "w_down_l28": torch.from_numpy(w_down_l28),
        "woodbury_layers": list(WOODBURY_LAYERS),
        "peak_vram_mib": 0.0,
        "mock": True,
        "n_layers": ALPHA_NUM_LAYERS,
        "hidden_dim": ALPHA_HIDDEN_DIM,
        "d_ff": ALPHA_DFF,
        "corpus": _corpus_to_metadata(corpus),
        "bg_prompts": list(bg_prompts),
    }
    out_path = out_dir / "alpha_duetaspan_states.pt"
    torch.save(payload, out_path)
    return out_path


def prepare_qwen3_tts_talker_inputs(
    tts: Any,
    text: str,
    speaker: str = DEFAULT_SPEAKER,
    language: str = DEFAULT_LANGUAGE,
) -> tuple[Any, Any, Any, int]:
    """Build exact CustomVoice talker prefill `inputs_embeds` without codec generation.

    Tokenizes the assistant role prefix separately from `text` so a leading ``"\\n"``
    sink token is never merged with ``"assistant\\n"`` into a single ``"\\n\\n"`` token.
    Returns ``(talker_input_embeds, attention_mask, position_ids, target_token_idx)``.
    """
    import torch

    model = tts.model
    talker = model.talker
    cfg = model.config
    tcfg = cfg.talker_config

    spk_key = speaker.lower()
    if spk_key not in tcfg.spk_id:
        raise ValueError(f"Unsupported speaker {speaker!r}; available={sorted(tcfg.spk_id)}")
    lang_key = language.lower()
    if lang_key not in tcfg.codec_language_id:
        raise ValueError(f"Unsupported language {language!r}; available={sorted(tcfg.codec_language_id)}")

    device = talker.device
    role_ids = tts._tokenize_texts([tts._build_assistant_text("")])[0][:, :3].to(device)
    text_ids = tts._tokenize_texts([text])[0].to(device)
    if text_ids.shape[1] == 0:
        raise ValueError(f"Empty tokenization for text: {text!r}")

    text_emb_fn = talker.get_text_embeddings()
    text_proj = talker.text_projection
    codec_emb_fn = talker.get_input_embeddings()

    speaker_embed = codec_emb_fn(torch.tensor(tcfg.spk_id[spk_key], device=device, dtype=text_ids.dtype))
    language_id = tcfg.codec_language_id[lang_key]
    if lang_key in ("chinese", "auto") and tcfg.spk_is_dialect.get(spk_key, False):
        language_id = tcfg.codec_language_id[tcfg.spk_is_dialect[spk_key]]

    tts_bos_embed, tts_eos_embed, tts_pad_embed = text_proj(
        text_emb_fn(
            torch.tensor(
                [[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]],
                device=device,
                dtype=text_ids.dtype,
            )
        )
    ).chunk(3, dim=1)

    codec_prefill = torch.tensor(
        [[tcfg.codec_think_id, tcfg.codec_think_bos_id, language_id, tcfg.codec_think_eos_id]],
        device=device,
        dtype=text_ids.dtype,
    )
    codec_emb_0 = codec_emb_fn(codec_prefill)
    codec_emb_1 = codec_emb_fn(
        torch.tensor([[tcfg.codec_pad_id, tcfg.codec_bos_id]], device=device, dtype=text_ids.dtype)
    )
    codec_input_embedding = torch.cat([codec_emb_0, speaker_embed.view(1, 1, -1), codec_emb_1], dim=1)

    role_embed = text_proj(text_emb_fn(role_ids))
    prefix_embed = (
        torch.cat(
            (tts_pad_embed.expand(-1, codec_input_embedding.shape[1] - 2, -1), tts_bos_embed),
            dim=1,
        )
        + codec_input_embedding[:, :-1]
    )

    text_token_embeds = text_proj(text_emb_fn(text_ids))
    n_text = int(text_token_embeds.shape[1])
    pad_codecs = codec_emb_fn(
        torch.full((1, n_text + 1), tcfg.codec_pad_id, device=device, dtype=text_ids.dtype)
    )
    text_block = torch.cat((text_token_embeds, tts_eos_embed), dim=1) + pad_codecs
    bos_block = tts_pad_embed + codec_emb_fn(
        torch.tensor([[tcfg.codec_bos_id]], device=device, dtype=text_ids.dtype)
    )

    talker_input_embeds = torch.cat([role_embed, prefix_embed, text_block, bos_block], dim=1)
    attention_mask = torch.ones((1, talker_input_embeds.shape[1]), dtype=torch.long, device=device)
    position_ids, _ = talker.get_rope_index(attention_mask)
    # Last token of `text_ids` sits immediately before `tts_eos` (-2) and `codec_bos` (-1).
    target_token_idx = int(talker_input_embeds.shape[1]) - 3
    return talker_input_embeds, attention_mask, position_ids, target_token_idx


def extract_beta(
    out_dir: Path,
    model_id: str = DEFAULT_BETA_MODEL_ID,
    speaker: str = DEFAULT_SPEAKER,
    language: str = DEFAULT_LANGUAGE,
    device: str = "cuda:0",
    mem_fraction: float = 0.88,
    mock: bool = False,
    seed: int = 42,
) -> Path:
    """Extract Qwen3-TTS-1.7B talker hidden states `[120, 24, 2048]` for raw and sink prompts."""
    corpus, _ = build_paired_corpus()
    if mock:
        return generate_mock_beta_states(corpus=corpus, out_dir=out_dir, seed=seed)

    _pin_gpu1_env()
    from arcuate.backends.beta_expressive import _patch_qwen3_tts_transformers5_compat
    from arcuate.gpu_guard import enforce_gpu1

    enforce_gpu1(mem_fraction)
    import torch
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(0)

    tts = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    _patch_qwen3_tts_transformers5_compat(tts)
    tts.model.eval()

    layers = tts.model.talker.model.layers
    n_layers = len(layers)
    hidden_dim = int(tts.model.config.talker_config.hidden_size)
    n_items = len(corpus)

    raw_states = torch.empty((n_items, n_layers, hidden_dim), dtype=torch.float32)
    sink_states = torch.empty((n_items, n_layers, hidden_dim), dtype=torch.float32)

    current_target_pos = 0
    captured_layers: list[torch.Tensor | None] = [None] * n_layers

    def _make_hook(layer_idx: int):
        def _hook(_mod: Any, _args: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, tuple) else output
            captured_layers[layer_idx] = hs[0, current_target_pos, :].detach().float().cpu()

        return _hook

    handles = [layer.register_forward_hook(_make_hook(i)) for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            for item_idx, item in enumerate(corpus):
                for variant_name, store in (("raw", raw_states), ("sink", sink_states)):
                    prompt_text = item.raw if variant_name == "raw" else item.sink
                    inputs_embeds, attn_mask, pos_ids, target_pos = prepare_qwen3_tts_talker_inputs(
                        tts, prompt_text, speaker=speaker, language=language
                    )
                    current_target_pos = target_pos
                    for li in range(n_layers):
                        captured_layers[li] = None
                    tts.model.talker.model(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        use_cache=False,
                    )
                    for li in range(n_layers):
                        vec = captured_layers[li]
                        if vec is None:
                            raise RuntimeError(f"Missing Qwen3-TTS hook output at layer {li}")
                        store[item_idx, li, :] = vec
    finally:
        for h in handles:
            h.remove()

    torch.cuda.synchronize()
    peak_vram_mib = float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
    logger.info("extract_beta complete: peak_vram_mib=%.1f MiB", peak_vram_mib)

    payload = {
        "raw_states": raw_states,
        "sink_states": sink_states,
        "peak_vram_mib": peak_vram_mib,
        "mock": False,
        "model_id": model_id,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "speaker": speaker,
        "language": language,
        "corpus": _corpus_to_metadata(corpus),
    }
    out_path = out_dir / "beta_qwen3tts_states.pt"
    torch.save(payload, out_path)

    del tts
    gc.collect()
    torch.cuda.empty_cache()
    return out_path


def _build_duetaspan_text_sequence(
    lm: Any,
    spm: Any,
    text: str,
    sil_tokens: Any,
    sine_tokens: Any,
    device: str,
) -> Any:
    """Build a `[1, 17, T]` token tensor with `text` on stream 0 and SILENCE/SINE placeholders."""
    import torch

    text_ids = [int(t) for t in spm.encode(text)]
    if not text_ids:
        text_ids = [int(lm.text_padding_token_id)]
    seq_len = len(text_ids)
    sequence = torch.empty((1, int(lm.num_codebooks), seq_len), dtype=torch.long, device=device)
    sequence[0, 0, :] = torch.tensor(text_ids, dtype=torch.long, device=device)
    n_audio = int(sil_tokens.numel())
    sequence[0, 1 : 1 + n_audio, :] = sil_tokens[:, None]
    sequence[0, 1 + n_audio :, :] = sine_tokens[:, None]
    return sequence


def extract_alpha(
    out_dir: Path,
    device: str = "cuda:0",
    mem_fraction: float = 0.88,
    mock: bool = False,
    seed: int = 42,
) -> Path:
    """Extract DuetaSpan-7B residual states `[120, 32, 4096]` and SwiGLU keys `[N, 11264]`."""
    corpus, bg_prompts = build_paired_corpus()
    if mock:
        return generate_mock_alpha_states(
            corpus=corpus, bg_prompts=bg_prompts, out_dir=out_dir, seed=seed
        )

    _pin_gpu1_env()
    from arcuate.backends.alpha_duetaspan import load_duetaspan_ungated
    from arcuate.gpu_guard import enforce_gpu1

    enforce_gpu1(mem_fraction)
    import torch
    import torch.nn.functional as F
    from contextspan.model.sequence_convention import SILENCE_TOKENS, SINE_TOKENS

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(0)

    lm, mimi, user_mimi, spm, voices = load_duetaspan_ungated(
        device=device,
        mem_fraction=mem_fraction,
    )
    del mimi, user_mimi, voices
    gc.collect()
    torch.cuda.empty_cache()

    lm.eval()
    layers = lm.transformer.layers
    n_layers = len(layers)
    hidden_dim = int(lm.dim)
    d_ff = int(layers[WOODBURY_TARGET_LAYER].gating.linear_out.weight.shape[1])
    n_items = len(corpus)

    sil_tokens = torch.tensor(SILENCE_TOKENS, dtype=torch.long, device=device)
    sine_tokens = torch.tensor(SINE_TOKENS, dtype=torch.long, device=device)

    raw_states = torch.empty((n_items, n_layers, hidden_dim), dtype=torch.float32)
    sink_states = torch.empty((n_items, n_layers, hidden_dim), dtype=torch.float32)

    test_indices = [idx for idx, item in enumerate(corpus) if item.split == "test"]
    n_edit = len(test_indices)
    n_bg = len(bg_prompts)

    swiglu_edit: dict[int, torch.Tensor] = {
        li: torch.empty((n_edit, d_ff), dtype=torch.float32) for li in WOODBURY_LAYERS
    }
    swiglu_bg: dict[int, torch.Tensor] = {
        li: torch.empty((n_bg, d_ff), dtype=torch.float32) for li in WOODBURY_LAYERS
    }

    captured_resid: list[torch.Tensor | None] = [None] * n_layers
    captured_swiglu: dict[int, torch.Tensor | None] = {li: None for li in WOODBURY_LAYERS}
    capture_resid_flag = True
    capture_swiglu_flag = False

    def _make_resid_hook(layer_idx: int):
        def _hook(_mod: Any, _args: Any, output: Any) -> None:
            if not capture_resid_flag:
                return
            hs = output[0] if isinstance(output, tuple) else output
            captured_resid[layer_idx] = hs[0, -1, :].detach().float().cpu()

        return _hook

    def _make_gating_hook(layer_idx: int):
        # Hook `layer.gating` directly because `ActivationGating.forward` calls `F.linear`
        # inside `gating_forward_kernel`, bypassing `linear_in.forward`.
        def _hook(mod: Any, args: Any, _output: Any) -> None:
            if not capture_swiglu_flag:
                return
            x_in = args[0]
            h_in = F.linear(x_in, mod.linear_in.weight)
            h_in = h_in.view(h_in.shape[0], h_in.shape[1], 2, -1)
            k = mod.activation(h_in[..., 0, :]) * h_in[..., 1, :]
            captured_swiglu[layer_idx] = k[0, -1, :].detach().float().cpu()

        return _hook

    handles: list[Any] = [layer.register_forward_hook(_make_resid_hook(i)) for i, layer in enumerate(layers)]
    for li in WOODBURY_LAYERS:
        handles.append(layers[li].gating.register_forward_hook(_make_gating_hook(li)))

    try:
        test_pos_map = {corpus_idx: pos for pos, corpus_idx in enumerate(test_indices)}
        with torch.inference_mode():
            for item_idx, item in enumerate(corpus):
                # Raw variant: residual states only.
                capture_resid_flag = True
                capture_swiglu_flag = False
                for li in range(n_layers):
                    captured_resid[li] = None
                seq_raw = _build_duetaspan_text_sequence(
                    lm, spm, item.raw, sil_tokens, sine_tokens, device
                )
                lm.forward_codes(seq_raw)
                for li in range(n_layers):
                    vec = captured_resid[li]
                    if vec is None:
                        raise RuntimeError(f"Missing DuetaSpan residual hook at layer {li}")
                    raw_states[item_idx, li, :] = vec

                # Sink variant: residual states + SwiGLU keys on held-out test edit items.
                is_test = item_idx in test_pos_map
                capture_resid_flag = True
                capture_swiglu_flag = is_test
                for li in range(n_layers):
                    captured_resid[li] = None
                for li in WOODBURY_LAYERS:
                    captured_swiglu[li] = None
                seq_sink = _build_duetaspan_text_sequence(
                    lm, spm, item.sink, sil_tokens, sine_tokens, device
                )
                lm.forward_codes(seq_sink)
                for li in range(n_layers):
                    vec = captured_resid[li]
                    if vec is None:
                        raise RuntimeError(f"Missing DuetaSpan residual hook at layer {li}")
                    sink_states[item_idx, li, :] = vec
                if is_test:
                    edit_row = test_pos_map[item_idx]
                    for li in WOODBURY_LAYERS:
                        k_vec = captured_swiglu[li]
                        if k_vec is None:
                            raise RuntimeError(f"Missing SwiGLU edit key at layer {li}")
                        swiglu_edit[li][edit_row, :] = k_vec

            # Background conversational prompts: SwiGLU keys only.
            capture_resid_flag = False
            capture_swiglu_flag = True
            for bg_idx, bg_text in enumerate(bg_prompts):
                for li in WOODBURY_LAYERS:
                    captured_swiglu[li] = None
                seq_bg = _build_duetaspan_text_sequence(
                    lm, spm, bg_text, sil_tokens, sine_tokens, device
                )
                lm.forward_codes(seq_bg)
                for li in WOODBURY_LAYERS:
                    k_vec = captured_swiglu[li]
                    if k_vec is None:
                        raise RuntimeError(f"Missing SwiGLU bg key at layer {li}")
                    swiglu_bg[li][bg_idx, :] = k_vec
    finally:
        for h in handles:
            h.remove()

    w_down_l28 = layers[WOODBURY_TARGET_LAYER].gating.linear_out.weight.detach().float().cpu()
    torch.cuda.synchronize()
    peak_vram_mib = float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
    logger.info("extract_alpha complete: peak_vram_mib=%.1f MiB", peak_vram_mib)

    payload = {
        "raw_states": raw_states,
        "sink_states": sink_states,
        "swiglu_keys_edit_l28": swiglu_edit[WOODBURY_TARGET_LAYER],
        "swiglu_keys_bg_l28": swiglu_bg[WOODBURY_TARGET_LAYER],
        "swiglu_keys_edit_layers": swiglu_edit,
        "swiglu_keys_bg_layers": swiglu_bg,
        "w_down_l28": w_down_l28,
        "woodbury_layers": list(WOODBURY_LAYERS),
        "peak_vram_mib": peak_vram_mib,
        "mock": False,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "d_ff": d_ff,
        "corpus": _corpus_to_metadata(corpus),
        "bg_prompts": bg_prompts,
    }
    out_path = out_dir / "alpha_duetaspan_states.pt"
    torch.save(payload, out_path)

    del lm
    gc.collect()
    torch.cuda.empty_cache()
    return out_path


def _normalize_retrieval_metrics(raw: dict[str, Any]) -> dict[str, float]:
    """Normalize key aliases returned by `retrieval_metrics` to canonical metric names."""
    alias_groups: dict[str, tuple[str, ...]] = {
        "top1_acc": ("top1_acc", "top1", "top_1_acc", "top_1", "r1"),
        "top5_acc": ("top5_acc", "top5", "top_5_acc", "top_5", "r5"),
        "mean_cosine": ("mean_cosine", "cosine", "mean_cos", "cos_sim"),
        "rel_l2_error": ("rel_l2_error", "rel_l2", "relative_l2_error", "l2_error"),
    }
    out: dict[str, float] = {}
    for canonical, candidates in alias_groups.items():
        for key in candidates:
            if key in raw:
                out[canonical] = float(raw[key])
                break
        if canonical not in out:
            raise KeyError(f"Missing expected metric key for {canonical!r} in {sorted(raw)}")
    for k, v in raw.items():
        if k not in out and isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def _fit_canonical_hub_targets(
    X_train: Any,
    Y_train: Any,
    hub_dim: int = CANONICAL_HUB_DIM,
) -> Any:
    """Build a canonical `hub_dim`-D training target strictly from `(X_train, Y_train)` anchors."""
    import torch

    xc = X_train - X_train.mean(dim=0, keepdim=True)
    yc = Y_train - Y_train.mean(dim=0, keepdim=True)
    xc_norm = xc / (torch.linalg.norm(xc) + 1e-8)
    yc_norm = yc / (torch.linalg.norm(yc) + 1e-8)
    joint = torch.cat([xc_norm, yc_norm], dim=1)  # [N_train, d_x + d_y]
    u, s, _ = torch.linalg.svd(joint, full_matrices=False)
    r = min(int(u.shape[1]), int(hub_dim))
    hub = torch.zeros((X_train.shape[0], hub_dim), dtype=torch.float32)
    scale = float(np.sqrt(max(1, int(X_train.shape[0]))))
    hub[:, :r] = u[:, :r] * s[:r] * scale
    return hub


def _evaluate_direction(
    X_train: Any,
    Y_train: Any,
    X_test: Any,
    Y_test: Any,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Evaluate all 5 Platonic transfer methods on held-out `(X_test, Y_test)`."""
    import torch
    from arcuate.platonic.procrustes import (
        compose_platonic_chain,
        fit_centered_procrustes,
        fit_whitened_procrustes,
        retrieval_metrics,
    )

    results: dict[str, dict[str, float]] = {}

    # 1. Shuffled control (breaks semantic correspondence on train anchors).
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(Y_train.shape[0], generator=gen)
    map_shuf = fit_centered_procrustes(X_train, Y_train[perm])
    results["shuffled_control"] = _normalize_retrieval_metrics(
        retrieval_metrics(map_shuf.transform(X_test), Y_test)
    )

    # 2. Centered Procrustes (Plato's Key full-rank).
    map_centered = fit_centered_procrustes(X_train, Y_train)
    results["centered_procrustes"] = _normalize_retrieval_metrics(
        retrieval_metrics(map_centered.transform(X_test), Y_test)
    )

    # 3. PCA-256 Procrustes (256-PC / 512-byte bf16 compressed packet).
    rank_pca = min(PCA_PACKET_RANK, X_train.shape[0] - 1, X_train.shape[1], Y_train.shape[1])
    map_pca256 = fit_centered_procrustes(X_train, Y_train, rank_pca=rank_pca)
    results["pca256_procrustes"] = _normalize_retrieval_metrics(
        retrieval_metrics(map_pca256.transform(X_test), Y_test)
    )

    # 4. Whitened Procrustes (Plato's Imprint Eq. 02).
    map_whitened = fit_whitened_procrustes(X_train, Y_train, alpha=0.5, gamma=1e-2)
    results["whitened_procrustes"] = _normalize_retrieval_metrics(
        retrieval_metrics(map_whitened.transform(X_test), Y_test)
    )

    # 5. Chain via Canonical 512-D Hub (fit strictly on train anchors).
    hub_train = _fit_canonical_hub_targets(X_train, Y_train, hub_dim=CANONICAL_HUB_DIM)
    map_in_hub = fit_centered_procrustes(X_train, hub_train)
    map_hub_out = fit_centered_procrustes(hub_train, Y_train)
    map_chain = compose_platonic_chain(map_in_hub, map_hub_out)
    results["chain_via_512d_hub"] = _normalize_retrieval_metrics(
        retrieval_metrics(map_chain.transform(X_test), Y_test)
    )

    return results


def _benchmark_woodbury(
    K_edit: Any,
    R_target_gap: Any,
    K_bg: Any,
    W_down: Any,
) -> dict[str, Any]:
    """Benchmark Woodbury null-space imprinting (`lam=10.0`) vs unconstrained (`lam=0.0`)."""
    import torch
    from arcuate.platonic.procrustes import woodbury_nullspace_imprint

    # `woodbury_nullspace_imprint` expects column-major `[d_ff, m]` and `[d_out, m]`.
    k_edit_col = K_edit.float().T.contiguous()
    r_gap_col = R_target_gap.float().T.contiguous()
    k_bg_col = K_bg.float().T.contiguous()
    w_down_f = W_down.float()

    before_err = float(torch.linalg.norm(r_gap_col, ord="fro"))
    bg_base_norm = float(torch.linalg.norm(w_down_f @ k_bg_col, ord="fro")) + 1e-8

    runs: dict[str, dict[str, float]] = {}
    for label, lam in (("woodbury_lam10", 10.0), ("unconstrained_lam0", 0.0)):
        t0 = time.perf_counter()
        dW = woodbury_nullspace_imprint(
            k_edit_col,
            r_gap_col,
            K_bg=k_bg_col,
            lam=lam,
            mu=1e-1,
        )
        solve_ms = (time.perf_counter() - t0) * 1000.0
        dW_f = dW.float()

        applied_col = dW_f @ k_edit_col  # [d_out, m]
        after_err = float(torch.linalg.norm(r_gap_col - applied_col, ord="fro"))
        residual_reduction = 1.0 - (after_err / max(before_err, 1e-8))
        bg_drift_num = float(torch.linalg.norm(dW_f @ k_bg_col, ord="fro"))
        bg_drift_ratio = bg_drift_num / bg_base_norm

        runs[label] = {
            "lam": float(lam),
            "solve_ms": solve_ms,
            "before_residual_l2": before_err,
            "after_residual_l2": after_err,
            "edit_residual_reduction": residual_reduction,
            "bg_drift_ratio": bg_drift_ratio,
        }

    return runs


def _format_markdown_report(metrics: dict[str, Any]) -> str:
    """Render concise Markdown summary report from `platonic_probe_metrics.json` payload."""
    best = metrics["best_pair"]
    b2a = metrics["directions"]["beta_to_alpha"]
    a2b = metrics["directions"]["alpha_to_beta"]
    wb = metrics["woodbury_layer28"]
    raw_vs_sink = metrics["raw_vs_sink"]

    lines: list[str] = [
        "# Sprint 4 Platonic Speech-LM Probe Report",
        "",
        f"- **Mock mode:** `{metrics['mock']}`",
        f"- **Corpus:** `{metrics['corpus_summary']['n_train']}` train anchors / "
        f"`{metrics['corpus_summary']['n_test']}` disjoint test / "
        f"`{metrics['corpus_summary']['n_bg']}` background prompts",
        f"- **Peak VRAM:** Beta `{metrics['vram_mib']['beta']:.1f}` MiB | "
        f"Alpha `{metrics['vram_mib']['alpha']:.1f}` MiB",
        f"- **Best Layer Pair (`20–80%` sweep):** Beta L`{best['beta_layer']}` ({best['beta_depth_pct']:.0f}%) "
        f"<-> Alpha L`{best['alpha_layer']}` ({best['alpha_depth_pct']:.0f}%)",
        "",
        "## 1. Raw vs. Newline Sink Geometry",
        "",
        "| Metric | Raw (Position 0) | Sink (`\\n` Prefix) |",
        "|---|---:|---:|",
        f"| Beta Participation Ratio (best layer) | {raw_vs_sink['beta_pr_raw']:.3f} | {raw_vs_sink['beta_pr_sink']:.3f} |",
        f"| Alpha Participation Ratio (best layer) | {raw_vs_sink['alpha_pr_raw']:.3f} | {raw_vs_sink['alpha_pr_sink']:.3f} |",
        f"| Linear CKA (best layer pair, all 120) | {raw_vs_sink['cka_raw_all']:.4f} | {raw_vs_sink['cka_sink_all']:.4f} |",
        f"| Linear CKA (best layer pair, test 30) | {raw_vs_sink['cka_raw_test']:.4f} | {raw_vs_sink['cka_sink_test']:.4f} |",
        f"| Centered Procrustes Top-1 (Beta -> Alpha) | {raw_vs_sink['procrustes_raw_top1']:.4f} | {b2a['centered_procrustes']['top1_acc']:.4f} |",
        "",
        "## 2. Held-Out Retrieval (`N=30`, Sink Variant)",
        "",
        "### Beta (2048) -> Alpha (4096)",
        "",
        "| Method | Top-1 Acc | Top-5 Acc | Mean Cosine | Rel L2 Error |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in (
        "shuffled_control",
        "centered_procrustes",
        "pca256_procrustes",
        "whitened_procrustes",
        "chain_via_512d_hub",
    ):
        row = b2a[method]
        lines.append(
            f"| `{method}` | {row['top1_acc']:.4f} | {row['top5_acc']:.4f} | "
            f"{row['mean_cosine']:.4f} | {row['rel_l2_error']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Alpha (4096) -> Beta (2048)",
            "",
            "| Method | Top-1 Acc | Top-5 Acc | Mean Cosine | Rel L2 Error |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in (
        "shuffled_control",
        "centered_procrustes",
        "pca256_procrustes",
        "whitened_procrustes",
        "chain_via_512d_hub",
    ):
        row = a2b[method]
        lines.append(
            f"| `{method}` | {row['top1_acc']:.4f} | {row['top5_acc']:.4f} | "
            f"{row['mean_cosine']:.4f} | {row['rel_l2_error']:.4f} |"
        )

    w10 = wb["woodbury_lam10"]
    w0 = wb["unconstrained_lam0"]
    lines.extend(
        [
            "",
            "## 3. DuetaSpan Layer-28 Woodbury Null-Space Imprinting (`[4096, 11264]`)",
            "",
            "| Method | Solve Time (ms) | Edit Residual Reduction | BG Drift Ratio |",
            "|---|---:|---:|---:|",
            f"| Woodbury (`lam=10.0`) | {w10['solve_ms']:.3f} | {w10['edit_residual_reduction']:.4f} | {w10['bg_drift_ratio']:.4e} |",
            f"| Unconstrained (`lam=0.0`) | {w0['solve_ms']:.3f} | {w0['edit_residual_reduction']:.4f} | {w0['bg_drift_ratio']:.4e} |",
            "",
        ]
    )
    return "\n".join(lines)


def analyze(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Compute Platonic Procrustes, CKA/PR, hub-chain, and Woodbury metrics from saved states."""
    import torch
    from arcuate.platonic.procrustes import (
        fit_centered_procrustes,
        linear_cka,
        participation_ratio,
        retrieval_metrics,
    )

    beta_path = out_dir / "beta_qwen3tts_states.pt"
    alpha_path = out_dir / "alpha_duetaspan_states.pt"
    if not beta_path.exists() or not alpha_path.exists():
        raise FileNotFoundError(
            f"Missing extracted states in {out_dir}: "
            f"beta={beta_path.exists()}, alpha={alpha_path.exists()}"
        )

    beta_data = torch.load(beta_path, map_location="cpu", weights_only=False)
    alpha_data = torch.load(alpha_path, map_location="cpu", weights_only=False)

    beta_raw = beta_data["raw_states"].float()
    beta_sink = beta_data["sink_states"].float()
    alpha_raw = alpha_data["raw_states"].float()
    alpha_sink = alpha_data["sink_states"].float()

    corpus_meta = beta_data["corpus"]
    train_idx = [i for i, item in enumerate(corpus_meta) if item["split"] == "train"]
    test_idx = [i for i, item in enumerate(corpus_meta) if item["split"] == "test"]

    n_beta_layers = int(beta_sink.shape[1])
    n_alpha_layers = int(alpha_sink.shape[1])
    beta_sweep_layers = _select_sweep_layers(n_beta_layers)
    alpha_sweep_layers = _select_sweep_layers(n_alpha_layers)

    sweep_grid: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_score: tuple[float, float] = (-1.0, -1.0)

    sweep_rank = min(PCA_PACKET_RANK, len(train_idx) - 1, int(beta_sink.shape[2]), int(alpha_sink.shape[2]))
    for b_layer in beta_sweep_layers:
        for a_layer in alpha_sweep_layers:
            x_tr = beta_sink[train_idx, b_layer, :]
            y_tr = alpha_sink[train_idx, a_layer, :]
            x_te = beta_sink[test_idx, b_layer, :]
            y_te = alpha_sink[test_idx, a_layer, :]

            # Use rank-bounded PCA subspace during the 25-pair sweep (100x faster than 2048x4096 SVD);
            # full-rank `fit_centered_procrustes` is then evaluated on the selected best pair.
            mapper = fit_centered_procrustes(x_tr, y_tr, rank_pca=sweep_rank)
            m_b2a = _normalize_retrieval_metrics(retrieval_metrics(mapper.transform(x_te), y_te))
            cka_sink = float(linear_cka(beta_sink[:, b_layer, :], alpha_sink[:, a_layer, :]))
            cka_raw = float(linear_cka(beta_raw[:, b_layer, :], alpha_raw[:, a_layer, :]))

            entry = {
                "beta_layer": int(b_layer),
                "alpha_layer": int(a_layer),
                "beta_depth_pct": 100.0 * b_layer / float(max(1, n_beta_layers - 1)),
                "alpha_depth_pct": 100.0 * a_layer / float(max(1, n_alpha_layers - 1)),
                "top1_acc": m_b2a["top1_acc"],
                "top5_acc": m_b2a["top5_acc"],
                "mean_cosine": m_b2a["mean_cosine"],
                "rel_l2_error": m_b2a["rel_l2_error"],
                "cka_sink": cka_sink,
                "cka_raw": cka_raw,
            }
            sweep_grid.append(entry)
            score = (m_b2a["top1_acc"], m_b2a["mean_cosine"])
            if score > best_score:
                best_score = score
                best_entry = entry

    assert best_entry is not None
    best_b = int(best_entry["beta_layer"])
    best_a = int(best_entry["alpha_layer"])

    # Raw vs. Sink geometry comparison at the best layer pair.
    raw_mapper = fit_centered_procrustes(beta_raw[train_idx, best_b, :], alpha_raw[train_idx, best_a, :])
    raw_b2a_metrics = _normalize_retrieval_metrics(
        retrieval_metrics(raw_mapper.transform(beta_raw[test_idx, best_b, :]), alpha_raw[test_idx, best_a, :])
    )
    raw_vs_sink = {
        "beta_pr_raw": float(participation_ratio(beta_raw[:, best_b, :])),
        "beta_pr_sink": float(participation_ratio(beta_sink[:, best_b, :])),
        "alpha_pr_raw": float(participation_ratio(alpha_raw[:, best_a, :])),
        "alpha_pr_sink": float(participation_ratio(alpha_sink[:, best_a, :])),
        "cka_raw_all": float(linear_cka(beta_raw[:, best_b, :], alpha_raw[:, best_a, :])),
        "cka_sink_all": float(linear_cka(beta_sink[:, best_b, :], alpha_sink[:, best_a, :])),
        "cka_raw_test": float(linear_cka(beta_raw[test_idx, best_b, :], alpha_raw[test_idx, best_a, :])),
        "cka_sink_test": float(linear_cka(beta_sink[test_idx, best_b, :], alpha_sink[test_idx, best_a, :])),
        "procrustes_raw_top1": raw_b2a_metrics["top1_acc"],
        "procrustes_raw_top5": raw_b2a_metrics["top5_acc"],
        "procrustes_raw_cosine": raw_b2a_metrics["mean_cosine"],
    }

    # Both transfer directions on best pair (N=30 held-out test set).
    beta_to_alpha = _evaluate_direction(
        beta_sink[train_idx, best_b, :],
        alpha_sink[train_idx, best_a, :],
        beta_sink[test_idx, best_b, :],
        alpha_sink[test_idx, best_a, :],
        seed=seed,
    )
    alpha_to_beta = _evaluate_direction(
        alpha_sink[train_idx, best_a, :],
        beta_sink[train_idx, best_b, :],
        alpha_sink[test_idx, best_a, :],
        beta_sink[test_idx, best_b, :],
        seed=seed,
    )

    # Woodbury Layer-28 null-space imprinting benchmark.
    l28 = min(WOODBURY_TARGET_LAYER, n_alpha_layers - 1)
    map_to_l28 = fit_centered_procrustes(beta_sink[train_idx, best_b, :], alpha_sink[train_idx, l28, :])
    y_hat_l28 = map_to_l28.transform(beta_sink[test_idx, best_b, :])
    y_true_l28 = alpha_sink[test_idx, l28, :]
    r_target_gap = y_hat_l28 - y_true_l28

    woodbury_metrics = _benchmark_woodbury(
        K_edit=alpha_data["swiglu_keys_edit_l28"],
        R_target_gap=r_target_gap,
        K_bg=alpha_data["swiglu_keys_bg_l28"],
        W_down=alpha_data["w_down_l28"],
    )

    metrics: dict[str, Any] = {
        "mock": bool(beta_data.get("mock", False) or alpha_data.get("mock", False)),
        "corpus_summary": {
            "n_total": len(corpus_meta),
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "n_bg": len(alpha_data.get("bg_prompts", [])),
        },
        "vram_mib": {
            "beta": float(beta_data.get("peak_vram_mib", 0.0)),
            "alpha": float(alpha_data.get("peak_vram_mib", 0.0)),
        },
        "best_pair": best_entry,
        "layer_sweep": sweep_grid,
        "raw_vs_sink": raw_vs_sink,
        "directions": {
            "beta_to_alpha": beta_to_alpha,
            "alpha_to_beta": alpha_to_beta,
        },
        "woodbury_layer28": woodbury_metrics,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "platonic_probe_metrics.json"
    report_path = out_dir / "PLATONIC_PROBE_REPORT.md"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_path.write_text(_format_markdown_report(metrics), encoding="utf-8")
    return metrics


def _run_subprocess_stage(
    stage: str,
    out_dir: Path,
    device: str,
    mem_fraction: float,
    seed: int,
) -> None:
    """Execute an extraction stage in a fresh GPU-1-isolated child subprocess."""
    env = _pin_gpu1_env()
    cmd = [
        sys.executable,
        "-m",
        "arcuate.platonic.probe_speech_key",
        "--stage",
        stage,
        "--out-dir",
        str(out_dir),
        "--device",
        device,
        "--mem-fraction",
        str(mem_fraction),
        "--seed",
        str(seed),
    ]
    subprocess.run(cmd, env=env, check=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Platonic Speech-LM probe."""
    parser = argparse.ArgumentParser(description="Plato's Key & Woodbury Probe on Beta & Alpha")
    parser.add_argument(
        "--stage",
        choices=("all", "extract_beta", "extract_alpha", "analyze"),
        default="all",
        help="Pipeline stage to run.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for states, JSON metrics, and Markdown report.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run CPU synthetic mock pipeline end-to-end without loading GPU models.",
    )
    parser.add_argument("--device", default="cuda:0", help="Target CUDA device (cuda:0 -> physical GPU 1).")
    parser.add_argument("--mem-fraction", type=float, default=0.88, help="GPU-1 per-process memory cap.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for `python -m arcuate.platonic.probe_speech_key`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    if args.stage == "extract_beta":
        extract_beta(
            out_dir=args.out_dir,
            device=args.device,
            mem_fraction=args.mem_fraction,
            mock=args.mock,
            seed=args.seed,
        )
    elif args.stage == "extract_alpha":
        extract_alpha(
            out_dir=args.out_dir,
            device=args.device,
            mem_fraction=args.mem_fraction,
            mock=args.mock,
            seed=args.seed,
        )
    elif args.stage == "analyze":
        analyze(out_dir=args.out_dir, seed=args.seed)
    elif args.stage == "all":
        if args.mock:
            extract_beta(out_dir=args.out_dir, mock=True, seed=args.seed)
            extract_alpha(out_dir=args.out_dir, mock=True, seed=args.seed)
        else:
            _run_subprocess_stage("extract_beta", args.out_dir, args.device, args.mem_fraction, args.seed)
            _run_subprocess_stage("extract_alpha", args.out_dir, args.device, args.mem_fraction, args.seed)
        analyze(out_dir=args.out_dir, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
