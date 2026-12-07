"""Strata 35B Platonic Tap Calibrator & Slot-Isolated Prefix Chart Builder (Sprint 10-13).

Parses offline ``STRATA_TAP_FILE`` (``'STAP'``) binary residual streams from an
isolated Strata 35B instance (e.g. ``http://127.0.0.1:8011``) or deterministic
synthetic streams (``--mock``), performs sink-guarded token pooling, selects the
optimal hidden layer via cross-validated Linear CKA and Whitened Procrustes
retrieval, exports a row-major ``[d_model, 256]`` IEEE ``bfloat16`` projection
matrix (``1,048,576`` bytes) matching ``k_platonic_project_bf16`` in
``verify_kernels.cu``, and fits both ``SlotIsolatedPrefixChart`` directly on the
exact quantized ``bf16`` coordinates and ``LexicalNullspaceProjector`` for word
stress control.

CLI:
    python -m arcuate.platonic.strata_35b_calibrator --mock --out-dir results/sprint10_13
    python -m arcuate.platonic.strata_35b_calibrator \\
        --strata-url http://127.0.0.1:8011 --tap-file /tmp/calib_35b.stap \\
        --out-dir results/sprint10_13
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import struct
import sys
import time
from typing import TYPE_CHECKING, Any
import urllib.error
import urllib.request

import numpy as np

if TYPE_CHECKING:
    import torch

    from arcuate.platonic.nullspace_word_stress import LexicalNullspaceProjector
    from arcuate.platonic.slot_isolated_tts import SlotIsolatedPrefixChart

logger = logging.getLogger(__name__)

STRATA_TAP_MAGIC = 0x50415453  # 'STAP' in little-endian
STRATA_TAP_VERSION = 1
DEFAULT_STRATA_URL = "http://127.0.0.1:8011"
DEFAULT_OUT_DIR = Path("results/sprint10_13")

DEFAULT_STRATA_35B_D_MODEL = 2048
DEFAULT_STRATA_35B_RANK_K = 256
DEFAULT_NULLSPACE_RANK = 128
DEFAULT_CANDIDATE_LAYERS: tuple[int, ...] = (8, 14, 24, 32)
DEFAULT_EOS_TOKEN_IDS: frozenset[int] = frozenset({151643, 151645, 248044, 248045, 248046})

AFFECT_LABELS_35B: tuple[str, ...] = (
    "excited",
    "urgent",
    "warm",
    "empathetic",
    "serious",
    "whisper",
    "sad",
    "calm",
)

_HEADER_STRUCT = struct.Struct("<IIII")  # magic, version, n_embd, n_taps
_RECORD_PREFIX_STRUCT = struct.Struct("<ii")  # pos, tok_id

_AFFECT_INSTRUCTS: dict[str, str] = {
    "excited": "Speak with bright enthusiasm, lively upward pitch inflection, and energetic pace.",
    "urgent": "Speak crisply with alert urgency, brisk momentum, and focused emphasis.",
    "warm": "Speak with genuine warmth, gentle smiling resonance, and friendly conversational ease.",
    "empathetic": "Speak with caring empathy, soft reassuring cadence, and attentive warmth.",
    "serious": "Speak firmly with measured gravity, steady cadence, and authoritative clarity.",
    "whisper": "Speak in a soft, quiet, hushed whisper close to the microphone.",
    "sad": "Speak quietly with subdued sorrow, slower pacing, and gentle downward inflection.",
    "calm": "Speak smoothly in a composed, unhurried, soothing, balanced tone.",
}

# 8 contrastive scenario pairs (16 prompts across opposing affects) + 10 diverse
# utterances per affect => 96 balanced calibration prompts across 8 affects.
_CONTRASTIVE_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "pair_01",
        "excited",
        "sad",
        "The restoration team finally reopened the harbor lighthouse this morning.",
        "React to the news about the harbor lighthouse reopening.",
    ),
    (
        "pair_02",
        "urgent",
        "calm",
        "Please move the calibration rack clear of the main corridor right away.",
        "Deliver an instruction about moving the calibration rack in the corridor.",
    ),
    (
        "pair_03",
        "warm",
        "serious",
        "Thank you for staying late to check every single sensor reading with me.",
        "Address a teammate who stayed late reviewing the sensor readings.",
    ),
    (
        "pair_04",
        "empathetic",
        "whisper",
        "Take all the time you need before stepping back into the conference room.",
        "Speak softly to someone feeling overwhelmed outside the conference room.",
    ),
    (
        "pair_05",
        "excited",
        "serious",
        "Our prototype passed all twelve acoustic benchmarks on the very first run.",
        "Announce the result of the twelve acoustic benchmark tests.",
    ),
    (
        "pair_06",
        "urgent",
        "warm",
        "Grab your coat and meet us at the north gate before the shuttle departs.",
        "Tell a friend to meet at the north gate before the shuttle leaves.",
    ),
    (
        "pair_07",
        "empathetic",
        "calm",
        "I know today felt exhausting, so let us handle the remaining checklist tomorrow.",
        "Reassure a colleague at the end of a demanding workday.",
    ),
    (
        "pair_08",
        "whisper",
        "sad",
        "Look over by the willow tree where the owls just landed on the branch.",
        "Point out the owls perched on the willow branch.",
    ),
)

_DIVERSE_UTTERANCES_BY_AFFECT: dict[str, tuple[tuple[str, str], ...]] = {
    "excited": (
        ("We just won the regional robotics championship in overtime!", "Celebrate winning a tough match."),
        ("Wait until you hear how clean the new strings sound in that hall.", "Share excitement about a concert hall."),
        ("Every single seat on the observatory deck cleared right before totality!", "React joyfully to clear skies."),
        ("They approved our deep-sea glider expedition for early next spring!", "Announce an approved research expedition."),
        ("I cannot believe we caught the midnight meteor shower from the ridge.", "Marvel at seeing a meteor shower."),
        ("The sourdough rose twice as high as yesterday's loaf!", "Share upbeat kitchen enthusiasm."),
        ("Look at those dolphins racing alongside the ferry bow right now.", "Point out dolphins from a ferry."),
        ("Our choir nailed the final modulation without a single breath slip.", "Celebrate a flawless rehearsal."),
        ("The antique telescope lens came out crystal clear after polishing.", "Express delight over a restored lens."),
        ("Guess who just landed the lead violin solo for Friday's premiere!", "Share thrilling musical news."),
    ),
    "urgent": (
        ("Shut the secondary intake valve immediately before pressure spikes!", "Give an urgent equipment command."),
        ("Board train four on platform two now—the doors close in ten seconds.", "Warn a commuter about departing doors."),
        ("Save the active checkpoint right now; the storm tripped the breaker.", "Alert an engineer to a power drop."),
        ("Keep everyone back from the wet concrete near the loading dock.", "Direct pedestrians away from a hazard."),
        ("Send the revised flight manifest to dispatch before noon sharp.", "Push for immediate dispatch handoff."),
        ("Watch out for the cyclist cutting across the crosswalk on your left!", "Call out a sudden traffic warning."),
        ("Switch the backup pump to manual override right this second.", "Call for immediate manual pump override."),
        ("Grab the medical kit from cabinet three and bring it upstairs fast.", "Request rapid retrieval of a first-aid kit."),
        ("Verify that every firewall rule rolled back cleanly before traffic resumes.", "Urgently check rollback status."),
        ("Hold the freight elevator—we have temperature-sensitive samples coming.", "Hold an elevator for cold samples."),
    ),
    "warm": (
        ("Come on in out of the drizzle; there is hot tea waiting on the table.", "Welcome a guest inside from rain."),
        ("Your handwritten note brightened my entire week more than you know.", "Thank a friend warmly for a note."),
        ("It is always wonderful seeing the whole neighborhood gather for autumn dinner.", "Greet neighbors at a community dinner."),
        ("I saved you the corner armchair beside the sunlit window.", "Offer a comfortable seat warmly."),
        ("You handled that presentation with so much grace and kindness today.", "Compliment a colleague warmly."),
        ("Let me wrap a fresh loaf of rosemary bread for your trip home.", "Offer homemade bread to a departing guest."),
        ("Listening to your stories around the porch lantern never gets old.", "Express fond appreciation on a porch."),
        ("Welcome back—we kept your studio desk exactly how you left it.", "Welcome a returning teammate."),
        ("Nothing beats sharing warm soup after walking through crisp October air.", "Enjoy a cozy meal together."),
        ("Please feel right at home while I brew another pot of coffee.", "Make a visitor feel comfortable."),
    ),
    "empathetic": (
        ("I hear how heavy this decision has been, and I am right here with you.", "Support a friend facing a hard choice."),
        ("It makes complete sense that you feel drained after carrying all that alone.", "Validate someone's exhaustion gently."),
        ("You do not have to rush an answer today; we can revisit it whenever you are ready.", "Offer patience without pressure."),
        ("I am truly sorry the memorial service fell on such a stormy afternoon.", "Express gentle condolences."),
        ("Take a slow breath—one setback does not erase months of careful effort.", "Encourage someone after a setback."),
        ("Let me take over the late shift so you can finally get some rest tonight.", "Offer practical relief to a tired peer."),
        ("Anyone in your shoes would feel unsettled after news like that.", "Acknowledge understandable worry."),
        ("Whenever you feel like talking through what happened, my phone is on.", "Offer steady availability."),
        ("Please be gentle with yourself while things are still settling down.", "Encourage self-compassion."),
        ("You showed real courage speaking honestly in front of the whole team.", "Affirm someone's vulnerability."),
    ),
    "serious": (
        ("The audit identified three compliance gaps that require formal sign-off.", "Present formal audit findings."),
        ("Every measurement in this report must remain reproducible under independent review.", "State strict scientific standards."),
        ("We cannot deploy the firmware update until thermal margins are verified.", "Enforce a release gate seriously."),
        ("Please review section four of the safety protocol before entering the bay.", "Issue a strict safety reminder."),
        ("Our primary obligation is protecting patient confidentiality across every node.", "Emphasize data privacy duty."),
        ("The committee rejected the waiver because baseline latency exceeded limits.", "Deliver a formal committee ruling."),
        ("Record the exact serial number and timestamp in the chain-of-custody log.", "Instruct precise logging discipline."),
        ("There is no room for guesswork when calibrating clinical monitoring hardware.", "Stress engineering rigor."),
        ("Effective Monday, all overnight runs require two-person verification.", "Announce a firm operational policy."),
        ("Let us focus strictly on verified telemetry rather than unconfirmed estimates.", "Redirect a meeting to verified facts."),
    ),
    "whisper": (
        ("Do not wake the baby—tiptoe past the nursery door to the hallway.", "Whisper instructions near a sleeping child."),
        ("Keep your voice down; the recital pianist is about to begin the nocturne.", "Whisper in a quiet concert hall."),
        ("Look closely at the fawn resting quietly in the tall fern behind us.", "Whisper while spotting wildlife."),
        ("Pass me the flashlight without rattling the latch on the wooden box.", "Whisper quietly in the dark."),
        ("The library reading room goes completely silent after nine o'clock.", "Whisper a reminder in a library."),
        ("Stay still for a second so the hummingbird lands on the feeder.", "Whisper near a garden feeder."),
        ("I tucked the surprise envelope under the edge of the porcelain saucer.", "Whisper a secret plan."),
        ("Let us slip out the side aisle quietly before the credits finish.", "Whisper in a dim theater."),
        ("Can you hear the soft rain tapping against the attic skylight?", "Whisper while listening to rain."),
        ("Breathe slowly and listen to the distant foghorn across the cove.", "Whisper calmly by a foggy cove."),
    ),
    "sad": (
        ("The old oak tree in the courtyard finally came down during last night's gale.", "Mourn the loss of a landmark tree."),
        ("It feels strange packing up the last boxes from a house we loved for decades.", "Reflect sadly on moving out."),
        ("Half the empty chairs in the theater reminded me of how many friends moved away.", "Express quiet loneliness."),
        ("We searched the shoreline until dusk, yet the missing rowboat never turned up.", "Recount a disheartening search."),
        ("Watching the family bookstore close its shutters for good really hurt.", "Share sorrow over a closing shop."),
        ("The handwritten letter arrived a week too late to change anything.", "Reflect wistfully on missed timing."),
        ("Rain streaked the train window while the station lights faded behind us.", "Describe a melancholy departure."),
        ("I kept meaning to call grandfather back, and now the house is quiet.", "Express quiet grief and regret."),
        ("Even the bright summer flowers could not lift the gloom in that empty hall.", "Convey subdued heaviness."),
        ("Sometimes all you can do is sit quietly with the disappointment for a while.", "Speak softly about disappointment."),
    ),
    "calm": (
        ("Set the ceramic kettle on low heat and let the leaves steep for four minutes.", "Give unhurried tea instructions."),
        ("Morning fog is drifting slowly across the meadow as the sun rises.", "Describe a peaceful morning scene."),
        ("We have plenty of time before the ferry boards, so let us stroll along the pier.", "Suggest an unhurried walk."),
        ("Check the water level once an hour and note the reading in the ledger.", "Give steady routine guidance."),
        ("Everything on the afternoon schedule is organized and running right on time.", "Give a calm status update."),
        ("Notice how evenly the tide rolls in across the smooth pebbles.", "Observe a tranquil shoreline."),
        ("Please sign the visitor book at the reception desk whenever you are ready.", "Offer relaxed check-in guidance."),
        ("Cool air from the open window keeps the studio comfortable all afternoon.", "Make a serene studio observation."),
        ("Take a steady pace up the switchbacks; the ridge lookout is half a mile ahead.", "Guide hikers steadily."),
        ("Fold the linen napkins neatly beside the stoneware plates before dinner.", "Describe calm table setting."),
    ),
}


def _build_calibration_prompts_35b() -> tuple[dict[str, Any], ...]:
    """Construct 96 affect-balanced prompts (12 per affect, including 8 contrastive pairs)."""
    by_affect: dict[str, list[dict[str, Any]]] = {aff: [] for aff in AFFECT_LABELS_35B}

    for pair_id, aff_a, aff_b, text, scenario in _CONTRASTIVE_SPECS:
        for aff, partner in ((aff_a, aff_b), (aff_b, aff_a)):
            by_affect[aff].append(
                {
                    "affect": aff,
                    "emotion": aff,
                    "text": text,
                    "prompt": f"{scenario} Respond in a {aff} tone with the spoken line: {text}",
                    "instruct": _AFFECT_INSTRUCTS[aff],
                    "contrast_pair_id": pair_id,
                    "contrast_partner": partner,
                }
            )

    for aff in AFFECT_LABELS_35B:
        for text, scenario in _DIVERSE_UTTERANCES_BY_AFFECT[aff]:
            by_affect[aff].append(
                {
                    "affect": aff,
                    "emotion": aff,
                    "text": text,
                    "prompt": f"{scenario} Speak naturally: {text}",
                    "instruct": _AFFECT_INSTRUCTS[aff],
                    "contrast_pair_id": None,
                    "contrast_partner": None,
                }
            )

    # Interleave across affects so prefixes of size 8*m remain affect-balanced.
    max_per_aff = max(len(v) for v in by_affect.values())
    ordered: list[dict[str, Any]] = []
    idx = 0
    for row in range(max_per_aff):
        for aff in AFFECT_LABELS_35B:
            if row < len(by_affect[aff]):
                item = dict(by_affect[aff][row])
                item["prompt_id"] = f"cal_{idx:03d}_{aff}"
                ordered.append(item)
                idx += 1
    return tuple(ordered)


CALIBRATION_PROMPTS_35B: tuple[dict[str, Any], ...] = _build_calibration_prompts_35b()


@dataclass
class StrataTapRecord:
    """Single token record parsed from a ``STRATA_TAP_FILE`` (``'STAP'``) binary stream."""

    pos: int
    tok_id: int
    states: np.ndarray  # float32[n_taps, n_embd]


@dataclass
class StrataTapData:
    """Parsed ``STRATA_TAP_FILE`` header, layer indices, and token residual records."""

    version: int
    n_embd: int
    tap_layers: list[int]
    records: list[StrataTapRecord]
    truncated_bytes: int = 0

    @property
    def n_taps(self) -> int:
        """Number of tapped transformer layers per record."""
        return len(self.tap_layers)

    def stacked_states(self) -> np.ndarray:
        """Return contiguous ``float32`` array of shape ``[N_records, n_taps, n_embd]``."""
        if not self.records:
            return np.zeros((0, self.n_taps, self.n_embd), dtype=np.float32)
        return np.stack([rec.states for rec in self.records], axis=0).astype(np.float32, copy=False)


def read_strata_tap_file(path: str | Path) -> StrataTapData:
    """Read a ``STRATA_TAP_FILE`` binary file written by Strata's ``verify.cpp``.

    Header layout:
        ``<IIII`` (``magic=0x50415453``, ``version=1``, ``n_embd``, ``n_taps``)
        followed by ``n_taps`` little-endian ``int32`` layer indices.
    Record layout:
        ``<ii`` (``pos``, ``tok_id``) followed by ``n_taps * n_embd`` ``float32``
        values (row-major ``[n_taps, n_embd]``). Truncated trailing records are
        ignored cleanly without raising.
    """
    tap_path = Path(path)
    raw = tap_path.read_bytes()
    if len(raw) < _HEADER_STRUCT.size:
        raise ValueError(
            f"STRATA_TAP_FILE {tap_path} too short for header ({len(raw)} < {_HEADER_STRUCT.size} bytes)"
        )

    magic, version, n_embd, n_taps = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != STRATA_TAP_MAGIC:
        raise ValueError(
            f"Invalid STRATA_TAP_FILE magic: expected 0x{STRATA_TAP_MAGIC:08X}, got 0x{magic:08X}"
        )
    if version != STRATA_TAP_VERSION:
        raise ValueError(f"Unsupported STRATA_TAP_FILE version: {version}")
    if n_embd == 0 or n_taps == 0:
        raise ValueError(f"Invalid STRATA_TAP_FILE geometry: n_embd={n_embd}, n_taps={n_taps}")

    layers_struct = struct.Struct(f"<{n_taps}i")
    header_total = _HEADER_STRUCT.size + layers_struct.size
    if len(raw) < header_total:
        raise ValueError(
            f"STRATA_TAP_FILE {tap_path} truncated inside tap_layers ({len(raw)} < {header_total} bytes)"
        )

    tap_layers = [int(x) for x in layers_struct.unpack_from(raw, _HEADER_STRUCT.size)]
    n_floats = int(n_taps) * int(n_embd)
    payload_bytes = n_floats * 4
    record_bytes = _RECORD_PREFIX_STRUCT.size + payload_bytes

    records: list[StrataTapRecord] = []
    offset = header_total
    total_len = len(raw)
    while offset + record_bytes <= total_len:
        pos, tok_id = _RECORD_PREFIX_STRUCT.unpack_from(raw, offset)
        vec_offset = offset + _RECORD_PREFIX_STRUCT.size
        states = np.frombuffer(raw, dtype="<f4", count=n_floats, offset=vec_offset).reshape(
            int(n_taps), int(n_embd)
        ).astype(np.float32, copy=True)
        records.append(StrataTapRecord(pos=int(pos), tok_id=int(tok_id), states=states))
        offset += record_bytes

    truncated_bytes = total_len - offset
    if truncated_bytes > 0:
        logger.warning(
            "Ignored %d truncated trailing bytes in %s (record size=%d bytes)",
            truncated_bytes,
            tap_path,
            record_bytes,
        )

    return StrataTapData(
        version=int(version),
        n_embd=int(n_embd),
        tap_layers=tap_layers,
        records=records,
        truncated_bytes=int(truncated_bytes),
    )


def write_strata_tap_file(
    path: str | Path,
    n_embd: int,
    tap_layers: Sequence[int],
    records: Sequence[StrataTapRecord | tuple[int, int, np.ndarray]],
    version: int = STRATA_TAP_VERSION,
) -> Path:
    """Write a ``STRATA_TAP_FILE`` (``'STAP'``) binary file matching Strata's ``verify.cpp``."""
    if version != STRATA_TAP_VERSION:
        raise ValueError(f"Unsupported STRATA_TAP_FILE version: {version}")
    if n_embd <= 0:
        raise ValueError(f"n_embd must be positive, got {n_embd}")
    layers_list = [int(layer) for layer in tap_layers]
    n_taps = len(layers_list)
    if n_taps <= 0:
        raise ValueError("tap_layers must be non-empty")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layers_struct = struct.Struct(f"<{n_taps}i")

    with out_path.open("wb") as fh:
        fh.write(_HEADER_STRUCT.pack(STRATA_TAP_MAGIC, int(version), int(n_embd), n_taps))
        fh.write(layers_struct.pack(*layers_list))
        for rec in records:
            if isinstance(rec, StrataTapRecord):
                pos, tok_id, states_arr = rec.pos, rec.tok_id, rec.states
            else:
                pos, tok_id, states_arr = rec
            arr = np.asarray(states_arr, dtype="<f4")
            if arr.shape == (n_taps * n_embd,):
                arr = arr.reshape(n_taps, n_embd)
            if arr.shape != (n_taps, n_embd):
                raise ValueError(
                    f"Record states shape {arr.shape} != expected ({n_taps}, {n_embd})"
                )
            fh.write(_RECORD_PREFIX_STRUCT.pack(int(pos), int(tok_id)))
            fh.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

    return out_path


def split_tap_records_by_prompt(records: Sequence[StrataTapRecord]) -> list[list[StrataTapRecord]]:
    """Segment a multi-prompt ``STAP`` stream into per-prompt sequences on position resets."""
    if not records:
        return []
    sequences: list[list[StrataTapRecord]] = []
    cur: list[StrataTapRecord] = []
    prev_pos: int | None = None
    for rec in records:
        if cur and (rec.pos == 0 or (prev_pos is not None and rec.pos <= prev_pos)):
            sequences.append(cur)
            cur = []
        cur.append(rec)
        prev_pos = rec.pos
    if cur:
        sequences.append(cur)
    return sequences


def pool_tap_sequence(
    records: Sequence[StrataTapRecord],
    eos_ids: Collection[int] = DEFAULT_EOS_TOKEN_IDS,
    min_pos: int = 1,
) -> torch.Tensor:
    """Pool non-sink, non-EOS token residuals into ``float32[n_taps, n_embd]``."""
    import torch

    eos_set = set(int(x) for x in eos_ids)
    kept = [rec.states for rec in records if rec.pos >= min_pos and rec.tok_id not in eos_set]
    if not kept:
        raise ValueError(
            f"No non-sink tokens remaining after filtering (min_pos={min_pos}, total={len(records)})"
        )
    stacked = np.stack(kept, axis=0).astype(np.float64, copy=False)
    pooled = stacked.mean(axis=0).astype(np.float32)
    return torch.from_numpy(pooled)


def pool_strata_tap_sequences(
    tap_sequences: Sequence[Sequence[StrataTapRecord]],
    eos_ids: Collection[int] = DEFAULT_EOS_TOKEN_IDS,
    min_pos: int = 1,
) -> torch.Tensor:
    """Pool ``N`` prompt tap sequences into ``float32[N, n_taps, n_embd]``."""
    import torch

    if not tap_sequences:
        raise ValueError("tap_sequences must be non-empty")
    rows = [pool_tap_sequence(seq, eos_ids=eos_ids, min_pos=min_pos) for seq in tap_sequences]
    return torch.stack(rows, dim=0)


def extract_layer_states_from_tap(
    tap_data: StrataTapData,
    prompt_sequences: Sequence[Sequence[StrataTapRecord]] | None = None,
    eos_ids: Collection[int] = DEFAULT_EOS_TOKEN_IDS,
    min_pos: int = 1,
) -> dict[int, torch.Tensor]:
    """Extract per-layer ``[N, n_embd]`` pooled state tensors keyed by layer index."""
    seqs = (
        list(prompt_sequences)
        if prompt_sequences is not None
        else split_tap_records_by_prompt(tap_data.records)
    )
    pooled = pool_strata_tap_sequences(seqs, eos_ids=eos_ids, min_pos=min_pos)
    return {int(layer_idx): pooled[:, tap_idx, :].contiguous() for tap_idx, layer_idx in enumerate(tap_data.tap_layers)}


def f32_to_bf16_u16(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert ``float32`` values of arbitrary shape to IEEE-754 ``bfloat16`` ``uint16`` bits (RNE)."""
    if hasattr(arr, "detach"):
        arr_np = arr.detach().cpu().numpy()
    else:
        arr_np = np.asarray(arr)
    f32 = np.ascontiguousarray(arr_np, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + bias) >> np.uint32(16)
    nan_bf16 = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(is_nan, nan_bf16, rounded).astype("<u2", copy=False)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert IEEE-754 ``bfloat16`` ``uint16`` bit patterns back to ``float32``."""
    arr = np.asarray(u16, dtype=np.uint16)
    u32 = arr.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def simulate_strata_bf16_proj_cpu(
    x_fp32: torch.Tensor | np.ndarray,
    proj_u16: np.ndarray,
    return_u16: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact Python/NumPy replica of ``k_platonic_project_bf16`` in ``verify_kernels.cu``.

    Unpacks row-major ``proj_u16`` (``[d_model, rank_k]``) from ``uint16`` bf16 bits to
    ``float32``, multiplies ``x_fp32 @ proj_f32`` in ``float32``, rounds the output to
    IEEE-754 ``bfloat16`` ``uint16`` bits via RNE, and unpacks back to ``float32``
    matching what ``PlatonicTapRing`` reads from ``/dev/shm``.
    """
    if hasattr(x_fp32, "detach"):
        x_np = x_fp32.detach().cpu().numpy()
    else:
        x_np = np.asarray(x_fp32)
    x_f32 = np.ascontiguousarray(x_np, dtype=np.float32)

    proj_arr = np.asarray(proj_u16, dtype=np.uint16)
    if proj_arr.ndim != 2:
        raise ValueError(f"Expected 2D proj_u16 [d_model, rank_k], got {proj_arr.shape}")
    d_model, rank_k = proj_arr.shape

    was_1d = x_f32.ndim == 1
    if was_1d:
        x_2d = x_f32.reshape(1, -1)
    elif x_f32.ndim == 2:
        x_2d = x_f32
    else:
        raise ValueError(f"Expected 1D or 2D x_fp32, got shape {x_f32.shape}")

    if x_2d.shape[1] != d_model:
        raise ValueError(f"Feature mismatch: x_fp32 has {x_2d.shape[1]}, proj_u16 expects {d_model}")

    proj_f32 = bf16_u16_to_f32(proj_arr)
    acc = (x_2d @ proj_f32).astype(np.float32, copy=False)
    out_u16 = f32_to_bf16_u16(acc)
    out_f32 = bf16_u16_to_f32(out_u16).astype(np.float32, copy=False)

    if was_1d:
        out_f32 = out_f32.reshape(rank_k)
        out_u16 = out_u16.reshape(rank_k)

    if return_u16:
        return out_f32, out_u16
    return out_f32


def _make_cv_folds(
    n_samples: int,
    labels: Sequence[str] | None,
    n_folds: int,
    seed: int,
) -> list[tuple[list[int], list[int]]]:
    """Build deterministic stratified (when labels suffice) or random k-fold indices."""
    eff_folds = max(2, min(int(n_folds), n_samples))
    rng = np.random.default_rng(seed)

    if labels is not None and len(labels) == n_samples:
        by_cls: dict[str, list[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            by_cls[str(lbl)].append(idx)
        fold_vals: list[list[int]] = [[] for _ in range(eff_folds)]
        for cls_name in sorted(by_cls):
            idxs = list(by_cls[cls_name])
            rng.shuffle(idxs)
            for pos, idx in enumerate(idxs):
                fold_vals[pos % eff_folds].append(idx)
    else:
        perm = rng.permutation(n_samples).tolist()
        fold_vals = [perm[f::eff_folds] for f in range(eff_folds)]

    all_idxs = set(range(n_samples))
    folds: list[tuple[list[int], list[int]]] = []
    for val_list in fold_vals:
        if not val_list:
            continue
        val_sorted = sorted(val_list)
        train_sorted = sorted(all_idxs - set(val_sorted))
        if train_sorted:
            folds.append((train_sorted, val_sorted))
    if not folds:
        raise ValueError(f"Unable to form CV folds for n_samples={n_samples}")
    return folds


def _compute_centroid_metrics(
    y_hat: torch.Tensor,
    y_train: torch.Tensor,
    train_labels: Sequence[str],
    val_labels: Sequence[str],
) -> tuple[float, float]:
    """Compute mean centered cosine to true class centroid and centroid Top-1 accuracy."""
    import torch
    import torch.nn.functional as F

    mu_tr = y_train.to(dtype=torch.float64).mean(dim=0, keepdim=True)
    yh_c = y_hat.to(dtype=torch.float64) - mu_tr
    yt_c = y_train.to(dtype=torch.float64) - mu_tr

    unique_labels = sorted(set(train_labels) & set(val_labels))
    if not unique_labels:
        return 0.0, 0.0

    centroids: list[torch.Tensor] = []
    for lbl in unique_labels:
        mask = [i for i, l in enumerate(train_labels) if l == lbl]
        centroids.append(yt_c[mask].mean(dim=0))

    cent_mat = F.normalize(torch.stack(centroids, dim=0), dim=-1, eps=1e-12)
    yh_norm = F.normalize(yh_c, dim=-1, eps=1e-12)
    sims = yh_norm @ cent_mat.T

    lbl_to_col = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    true_cos_sum = 0.0
    hits = 0
    valid_n = 0
    for i, lbl in enumerate(val_labels):
        col = lbl_to_col.get(lbl)
        if col is None:
            continue
        valid_n += 1
        true_cos_sum += float(sims[i, col].item())
        if int(sims[i].argmax().item()) == col:
            hits += 1
    if valid_n == 0:
        return 0.0, 0.0
    return true_cos_sum / float(valid_n), hits / float(valid_n)


def _compute_orthonormal_proj_matrix(
    x_best: torch.Tensor,
    y_target: torch.Tensor,
    rank_k: int,
    alpha: float,
    gamma: float,
    seed: int,
) -> torch.Tensor:
    """Build orthonormal ``[d_model, rank_k]`` matrix prioritized by Procrustes & PCA modes."""
    import torch

    from arcuate.platonic.procrustes import fit_whitened_procrustes

    d_model = int(x_best.shape[1])
    if d_model < rank_k:
        raise ValueError(f"d_model ({d_model}) must be >= rank_k ({rank_k})")

    x64 = x_best.detach().cpu().to(dtype=torch.float64)
    y64 = y_target.detach().cpu().to(dtype=torch.float64)
    xc = x64 - x64.mean(dim=0, keepdim=True)

    # Start with left singular vectors of the fitted Whitened Procrustes operator
    # so target-aligned directions occupy the leading coordinates, then append
    # residual principal directions of X_best.
    w_map = fit_whitened_procrustes(x64, y64, alpha=alpha, gamma=gamma, dtype=torch.float64)
    u_op, _, _ = torch.linalg.svd(w_map.operator, full_matrices=False)
    r_op = min(rank_k, int(u_op.shape[1]), int(x64.shape[0]) - 1)
    q_parts: list[torch.Tensor] = []
    if r_op > 0:
        q_parts.append(u_op[:, :r_op])

    q_cur = torch.cat(q_parts, dim=1) if q_parts else torch.empty((d_model, 0), dtype=torch.float64)
    if q_cur.shape[1] < rank_k:
        xc_resid = xc - (xc @ q_cur) @ q_cur.T if q_cur.shape[1] > 0 else xc
        _, s_res, vh_res = torch.linalg.svd(xc_resid, full_matrices=False)
        keep_mask = s_res > 1e-10
        v_res = vh_res[keep_mask].T
        if v_res.shape[1] > 0:
            if q_cur.shape[1] > 0:
                v_res = v_res - q_cur @ (q_cur.T @ v_res)
                q_res, r_res = torch.linalg.qr(v_res)
                valid_cols = torch.abs(torch.diag(r_res)) > 1e-9
                v_res = q_res[:, valid_cols]
            need = rank_k - int(q_cur.shape[1])
            if v_res.shape[1] > 0:
                q_cur = torch.cat([q_cur, v_res[:, :need]], dim=1)

    if q_cur.shape[1] < rank_k:
        need = rank_k - int(q_cur.shape[1])
        gen = torch.Generator(device="cpu").manual_seed(seed + 909)
        rand_mat = torch.randn((d_model, need + 16), generator=gen, dtype=torch.float64)
        if q_cur.shape[1] > 0:
            rand_mat = rand_mat - q_cur @ (q_cur.T @ rand_mat)
        q_rand, _ = torch.linalg.qr(rand_mat)
        q_cur = torch.cat([q_cur, q_rand[:, :need]], dim=1)

    # Final column-preserving QR ensures machine-precision orthonormality.
    q_orth, _ = torch.linalg.qr(q_cur[:, :rank_k])
    return q_orth.to(dtype=torch.float32).contiguous()


def select_best_35b_layer_and_export_proj(
    layer_states: dict[int, torch.Tensor],
    target_states: torch.Tensor,
    out_proj_path: str | Path,
    rank_k: int = DEFAULT_STRATA_35B_RANK_K,
    labels: Sequence[str] | None = None,
    n_folds: int = 5,
    seed: int = 42,
    alpha: float = 0.5,
    gamma: float = 1e-2,
) -> dict[str, Any]:
    """Select optimal 35B layer via CV CKA + Whitened Procrustes and export ``bf16`` chart.

    Evaluates held-out cross-validated Linear CKA, Whitened Procrustes retrieval
    Top-1 / Top-5 / mean cosine, and centroid cosine for each candidate layer in
    ``layer_states``, picks ``best_layer``, computes an orthonormal ``[d_model, rank_k]``
    projection matrix, converts it via ``torch.bfloat16.view(torch.uint16)``, and
    writes row-major ``proj_bf16[i * rank_k + k]`` to ``out_proj_path``.
    """
    import torch

    from arcuate.platonic.procrustes import fit_whitened_procrustes, linear_cka, retrieval_metrics

    if not layer_states:
        raise ValueError("layer_states must be non-empty")
    if rank_k <= 0:
        raise ValueError(f"rank_k must be positive, got {rank_k}")

    y_raw = torch.as_tensor(target_states).detach().cpu().float()
    if y_raw.ndim == 3:
        y_flat = y_raw.reshape(y_raw.shape[0], -1)
    elif y_raw.ndim == 2:
        y_flat = y_raw
    else:
        raise ValueError(f"Expected 2D or 3D target_states, got shape {tuple(y_raw.shape)}")

    n_samples = int(y_flat.shape[0])
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples for CV layer selection, got {n_samples}")

    folds = _make_cv_folds(n_samples=n_samples, labels=labels, n_folds=n_folds, seed=seed)
    per_layer_metrics: dict[int, dict[str, float]] = {}

    for layer_idx in sorted(layer_states):
        x_layer = torch.as_tensor(layer_states[layer_idx]).detach().cpu().float()
        if x_layer.ndim != 2 or x_layer.shape[0] != n_samples:
            raise ValueError(
                f"Layer {layer_idx} shape {tuple(x_layer.shape)} incompatible with N={n_samples}"
            )

        fold_rows: list[dict[str, float]] = []
        for train_idx, val_idx in folds:
            x_tr, x_va = x_layer[train_idx], x_layer[val_idx]
            y_tr, y_va = y_flat[train_idx], y_flat[val_idx]

            w_map = fit_whitened_procrustes(x_tr, y_tr, alpha=alpha, gamma=gamma)
            y_hat = w_map.transform(x_va)

            cka_val = float(linear_cka(x_va, y_va))
            pred_cka_val = float(linear_cka(y_hat, y_va))
            ret = retrieval_metrics(y_hat, y_va)

            if labels is not None and len(labels) == n_samples:
                tr_lbl = [str(labels[i]) for i in train_idx]
                va_lbl = [str(labels[i]) for i in val_idx]
                cent_cos, cent_top1 = _compute_centroid_metrics(y_hat, y_tr, tr_lbl, va_lbl)
            else:
                cent_cos = float(ret["mean_cosine"])
                cent_top1 = float(ret["top1"])

            fold_rows.append(
                {
                    "linear_cka": cka_val,
                    "pred_cka": pred_cka_val,
                    "top1": float(ret["top1"]),
                    "top5": float(ret["top5"]),
                    "mean_cosine": float(ret["mean_cosine"]),
                    "rel_l2_error": float(ret["rel_l2_error"]),
                    "centroid_cosine": float(cent_cos),
                    "centroid_top1": float(cent_top1),
                }
            )

        agg = {k: float(np.mean([row[k] for row in fold_rows])) for k in fold_rows[0]}
        agg["selection_score"] = (
            0.40 * agg["top1"]
            + 0.30 * agg["linear_cka"]
            + 0.30 * max(0.0, agg["centroid_cosine"])
        )
        per_layer_metrics[int(layer_idx)] = agg

    best_layer = max(
        sorted(per_layer_metrics),
        key=lambda l_idx: (
            per_layer_metrics[l_idx]["selection_score"],
            per_layer_metrics[l_idx]["top1"],
            per_layer_metrics[l_idx]["linear_cka"],
        ),
    )

    x_best = torch.as_tensor(layer_states[best_layer]).detach().cpu().float()
    proj_matrix = _compute_orthonormal_proj_matrix(
        x_best=x_best,
        y_target=y_flat,
        rank_k=rank_k,
        alpha=alpha,
        gamma=gamma,
        seed=seed,
    )

    proj_bf16_tensor = proj_matrix.to(dtype=torch.bfloat16).contiguous()
    proj_u16_tensor = proj_bf16_tensor.view(torch.uint16).cpu().contiguous()
    bf16_proj = proj_u16_tensor.numpy().astype("<u2", copy=True)

    proj_path = Path(out_proj_path)
    proj_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = bf16_proj.tobytes(order="C")
    proj_path.write_bytes(raw_bytes)

    return {
        "best_layer": int(best_layer),
        "per_layer_metrics": per_layer_metrics,
        "proj_matrix": proj_matrix,
        "bf16_proj": bf16_proj,
        "out_proj_path": proj_path,
        "n_bytes": len(raw_bytes),
        "d_model": int(proj_matrix.shape[0]),
        "rank_k": int(proj_matrix.shape[1]),
    }


def fit_35b_nullspace_stress_chart(
    vocab_embeddings: torch.Tensor,
    rank: int = DEFAULT_NULLSPACE_RANK,
) -> dict[str, Any]:
    """Fit ``LexicalNullspaceProjector`` on talker vocabulary embeddings for 35B stress control."""
    import torch

    from arcuate.platonic.nullspace_word_stress import LexicalNullspaceProjector

    vocab_t = torch.as_tensor(vocab_embeddings).detach().cpu().float()
    projector = LexicalNullspaceProjector.fit_from_token_embeddings(vocab_t, rank=rank)
    return {
        "projector": projector,
        "U_lex": projector.U_lex.detach().cpu(),
        "mu_vocab": projector.mu_vocab.detach().cpu(),
        "singular_values": projector.singular_values.detach().cpu(),
        "rank": int(projector.rank),
        "explained_variance_ratio": float(projector.explained_variance_ratio),
        "vocab_size": int(vocab_t.shape[0]),
        "hidden_dim": int(vocab_t.shape[1]),
    }


def save_35b_bundle(
    path: str | Path,
    *,
    best_layer: int,
    bf16_proj: np.ndarray | torch.Tensor,
    slot_chart: SlotIsolatedPrefixChart,
    nullspace_chart: dict[str, Any],
    proj_matrix: torch.Tensor | None = None,
    layer_metrics: dict[int, dict[str, float]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist the complete calibrated 35B bundle (projection, slot chart, nullspace projector)."""
    import torch

    from arcuate.platonic.slot_isolated_tts import K_STYLE_SLOTS, L_CLOSE, L_OPEN, L_PREFIX

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    proj_u16_arr = np.asarray(bf16_proj, dtype=np.uint16)
    projector = nullspace_chart["projector"]

    payload: dict[str, Any] = {
        "best_layer": int(best_layer),
        "bf16_proj": torch.from_numpy(proj_u16_arr.astype(np.uint16, copy=True)),
        "proj_matrix": None if proj_matrix is None else proj_matrix.detach().cpu().float(),
        "layer_metrics": dict(layer_metrics or {}),
        "metadata": dict(metadata or {}),
        "slot_chart": {
            "layer_brain": int(slot_chart.layer_brain),
            "e_open": slot_chart.e_open.detach().cpu().float(),
            "e_close": slot_chart.e_close.detach().cpu().float(),
            "native_rms": float(slot_chart.native_rms),
            "k_style_slots": K_STYLE_SLOTS,
            "l_open": L_OPEN,
            "l_close": L_CLOSE,
            "l_prefix": L_PREFIX,
            "slot_maps_full": [
                {
                    "mu_a": m.mu_a.detach().cpu(),
                    "mu_b": m.mu_b.detach().cpu(),
                    "operator": m.operator.detach().cpu(),
                    "alpha": float(m.alpha),
                    "gamma": float(m.gamma),
                    "scale": float(m.scale),
                    "rank": m.rank,
                }
                for m in slot_chart.slot_maps_full
            ],
            "slot_maps_256": [
                {
                    "mu_a": m.pca_map.mu_a.detach().cpu(),
                    "mu_b": m.pca_map.mu_b.detach().cpu(),
                    "rotation": m.pca_map.rotation.detach().cpu(),
                    "scale": float(m.pca_map.scale),
                    "pca_a": None if m.pca_map.pca_a is None else m.pca_map.pca_a.detach().cpu(),
                    "pca_b": None if m.pca_map.pca_b is None else m.pca_map.pca_b.detach().cpu(),
                    "rank_pca": m.pca_map.rank_pca,
                    "pkt_mu_b": m.mu_b.detach().cpu(),
                    "basis_b": m.basis_b.detach().cpu(),
                    "packet_rank": int(m.packet_rank),
                    "packet_bytes": int(m.packet_bytes),
                }
                for m in slot_chart.slot_maps_256
            ],
        },
        "nullspace_chart": {
            "U_lex": projector.U_lex.detach().cpu(),
            "mu_vocab": projector.mu_vocab.detach().cpu(),
            "singular_values": projector.singular_values.detach().cpu(),
            "rank": int(projector.rank),
            "explained_variance_ratio": float(projector.explained_variance_ratio),
            "vocab_size": int(nullspace_chart.get("vocab_size", 0)),
            "hidden_dim": int(nullspace_chart.get("hidden_dim", projector.U_lex.shape[0])),
        },
    }
    torch.save(payload, out_path)
    return out_path


def load_35b_bundle(path: str | Path) -> dict[str, Any]:
    """Load and reconstruct a 35B calibration bundle saved by :func:`save_35b_bundle`."""
    import torch

    from arcuate.platonic.brain_to_tts_bridge import PCA256PacketMap
    from arcuate.platonic.nullspace_word_stress import LexicalNullspaceProjector
    from arcuate.platonic.procrustes import PlatonicMap, WhitenedPlatonicMap
    from arcuate.platonic.slot_isolated_tts import SlotIsolatedPrefixChart

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    sc = payload["slot_chart"]
    slot_maps_full = tuple(
        WhitenedPlatonicMap(
            mu_a=d["mu_a"],
            mu_b=d["mu_b"],
            operator=d["operator"],
            alpha=float(d["alpha"]),
            gamma=float(d["gamma"]),
            scale=float(d["scale"]),
            rank=d.get("rank"),
        )
        for d in sc["slot_maps_full"]
    )
    slot_maps_256 = tuple(
        PCA256PacketMap(
            pca_map=PlatonicMap(
                mu_a=d["mu_a"],
                mu_b=d["mu_b"],
                rotation=d["rotation"],
                scale=float(d["scale"]),
                pca_a=d.get("pca_a"),
                pca_b=d.get("pca_b"),
                rank_pca=d.get("rank_pca"),
            ),
            mu_b=d["pkt_mu_b"],
            basis_b=d["basis_b"],
            packet_rank=int(d["packet_rank"]),
            packet_bytes=int(d["packet_bytes"]),
        )
        for d in sc["slot_maps_256"]
    )
    slot_chart = SlotIsolatedPrefixChart(
        e_open=sc["e_open"],
        e_close=sc["e_close"],
        native_rms=float(sc["native_rms"]),
        slot_maps_full=slot_maps_full,
        slot_maps_256=slot_maps_256,
        layer_brain=int(sc.get("layer_brain", 14)),
    )

    nc = payload["nullspace_chart"]
    projector = LexicalNullspaceProjector(
        U_lex=nc["U_lex"],
        mu_vocab=nc["mu_vocab"],
        singular_values=nc["singular_values"],
        rank=int(nc["rank"]),
        explained_variance_ratio=float(nc["explained_variance_ratio"]),
    )
    nullspace_chart = {
        "projector": projector,
        "U_lex": projector.U_lex,
        "mu_vocab": projector.mu_vocab,
        "singular_values": projector.singular_values,
        "rank": int(projector.rank),
        "explained_variance_ratio": float(projector.explained_variance_ratio),
        "vocab_size": int(nc.get("vocab_size", 0)),
        "hidden_dim": int(nc.get("hidden_dim", projector.U_lex.shape[0])),
    }

    bf16_proj_np = payload["bf16_proj"].detach().cpu().numpy().astype(np.uint16, copy=False)
    return {
        "best_layer": int(payload["best_layer"]),
        "bf16_proj": bf16_proj_np,
        "proj_matrix": payload.get("proj_matrix"),
        "layer_metrics": dict(payload.get("layer_metrics") or {}),
        "metadata": dict(payload.get("metadata") or {}),
        "slot_chart": slot_chart,
        "nullspace_chart": nullspace_chart,
    }


def _assert_safe_strata_url(strata_url: str) -> None:
    """Guardrail: prevent calibration scripts from hitting live production Strata (:8010)."""
    if ":8010" in strata_url:
        raise ValueError(
            f"Refusing to send calibration requests to {strata_url!r}: port 8010 is reserved "
            "for the live Strata server. Use an isolated offline port such as http://127.0.0.1:8011."
        )


def harvest_strata_taps_from_server(
    strata_url: str,
    prompts: Sequence[dict[str, Any]],
    tap_file: str | Path | None = None,
    timeout_s: float = 30.0,
) -> StrataTapData:
    """Send calibration prompts to an offline Strata server and parse the resulting ``STAP`` file."""
    _assert_safe_strata_url(strata_url)
    if tap_file is None:
        raise ValueError(
            "Harvesting full 2048-D multi-layer taps from a live offline Strata server requires "
            "--tap-file pointing to the server's STRATA_TAP_FILE path."
        )

    endpoint = f"{strata_url.rstrip('/')}/v1/chat/completions"
    for item in prompts:
        payload = {
            "model": "default",
            "messages": [
                {"role": "user", "content": str(item["prompt"])},
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                resp.read()
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to query offline Strata server at {endpoint}: {exc}"
            ) from exc

    tap_path = Path(tap_file)
    if not tap_path.is_file():
        raise FileNotFoundError(
            f"Expected STRATA_TAP_FILE at {tap_path} after querying {endpoint}, but file does not exist."
        )
    return read_strata_tap_file(tap_path)


def _synthesize_mock_stap_and_targets(
    prompts: Sequence[dict[str, Any]],
    tap_path: Path,
    candidate_layers: Sequence[int],
    d_model: int,
    seed: int,
) -> tuple[StrataTapData, Any, Any, Any, Any]:
    """Create deterministic synthetic ``STAP`` stream, TTS slot targets, and vocab embeddings."""
    import torch

    from arcuate.platonic.brain_to_tts_bridge import _fast_orthogonal_matrix
    from arcuate.platonic.slot_isolated_tts import _synthesize_mock_slot_targets

    n_prompts = len(prompts)
    layers = [int(l) for l in candidate_layers]
    n_taps = len(layers)
    latent_dim = 32
    rng = np.random.default_rng(seed)

    affect_list = sorted({str(p["affect"]) for p in prompts})
    q_aff, _ = np.linalg.qr(rng.standard_normal((latent_dim, len(affect_list))))
    aff_vecs = {aff: q_aff[:, i].astype(np.float32) for i, aff in enumerate(affect_list)}

    q_shared, _ = np.linalg.qr(rng.standard_normal((d_model, latent_dim)))
    q_shared = q_shared[:, :latent_dim].astype(np.float32)

    # Designate layer 14 (or middle candidate) as highest-SNR layer so CV selection is unambiguous.
    preferred_layer = 14 if 14 in layers else layers[len(layers) // 2]
    layer_snrs: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}
    for tap_idx, layer_idx in enumerate(layers):
        l_rng = np.random.default_rng(seed + 1000 + layer_idx)
        rot_l, _ = np.linalg.qr(l_rng.standard_normal((latent_dim, latent_dim)))
        proj_l = q_shared @ rot_l.astype(np.float32)
        bias_l = l_rng.normal(0.0, 0.05, size=(d_model,)).astype(np.float32)
        signal_gain = 2.4 if layer_idx == preferred_layer else (0.55 + 0.15 * tap_idx)
        noise_std = 0.015 if layer_idx == preferred_layer else 0.18
        layer_snrs[layer_idx] = (signal_gain, proj_l, bias_l)
        _ = noise_std

    records: list[StrataTapRecord] = []
    latent_rows = np.zeros((n_prompts, latent_dim), dtype=np.float32)
    for p_idx, item in enumerate(prompts):
        aff = str(item["affect"])
        text_vec = rng.standard_normal(latent_dim).astype(np.float32)
        text_vec /= float(np.linalg.norm(text_vec) + 1e-8)
        z = 0.88 * aff_vecs[aff] + 0.25 * text_vec
        z /= float(np.linalg.norm(z) + 1e-8)
        latent_rows[p_idx] = z

        # Emit sink token (pos=0), 3 content tokens (pos=1..3), and 1 EOS token (pos=4).
        for pos in range(5):
            tok_id = 248045 if pos == 0 else (151645 if pos == 4 else 1000 + p_idx * 10 + pos)
            states = np.zeros((n_taps, d_model), dtype=np.float32)
            for tap_idx, layer_idx in enumerate(layers):
                signal_gain, proj_l, bias_l = layer_snrs[layer_idx]
                if pos == 0:
                    # Massive sink perturbation on pos=0 to verify sink-guarded pooling drops pos==0.
                    states[tap_idx] = rng.normal(0.0, 8.0, size=(d_model,)).astype(np.float32)
                elif pos == 4:
                    # EOS token distortion to verify EOS filtering.
                    states[tap_idx] = rng.normal(0.0, 5.0, size=(d_model,)).astype(np.float32)
                else:
                    noise_std = 0.012 if layer_idx == preferred_layer else 0.16
                    tok_jitter = rng.normal(0.0, noise_std, size=(d_model,)).astype(np.float32)
                    states[tap_idx] = bias_l + signal_gain * (z @ proj_l.T) + tok_jitter
            records.append(StrataTapRecord(pos=pos, tok_id=tok_id, states=states))

    write_strata_tap_file(tap_path, n_embd=d_model, tap_layers=layers, records=records)
    tap_data = read_strata_tap_file(tap_path)

    # Synthesize slot targets aligned directly to preferred_layer pooled representations.
    pooled_by_layer = extract_layer_states_from_tap(tap_data)
    slot_targets, e_open, e_close = _synthesize_mock_slot_targets(
        pooled_by_layer[preferred_layer], seed=seed
    )

    # Synthetic vocab embeddings for LexicalNullspaceProjector.
    v_rng = np.random.default_rng(seed + 333)
    vocab_rank = 64
    q_lex = _fast_orthogonal_matrix(d_model, vocab_rank, v_rng)
    coeffs = v_rng.standard_normal((512, vocab_rank)).astype(np.float32) * np.linspace(3.0, 0.5, vocab_rank)[None, :]
    vocab_embeddings = torch.from_numpy(
        (coeffs @ q_lex.T + 0.02 * v_rng.standard_normal((512, d_model))).astype(np.float32)
    )
    return tap_data, slot_targets, e_open, e_close, vocab_embeddings


def run_strata_35b_calibration(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    strata_url: str = DEFAULT_STRATA_URL,
    tap_file: str | Path | None = None,
    candidate_layers: Sequence[int] = DEFAULT_CANDIDATE_LAYERS,
    rank_k: int = DEFAULT_STRATA_35B_RANK_K,
    nullspace_rank: int = DEFAULT_NULLSPACE_RANK,
    mock: bool = False,
    seed: int = 42,
    mem_fraction: float = 0.88,
    max_prompts: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end Strata 35B calibration (layer selection, bf16 chart, slot chart, nullspace)."""
    if not mock:
        from arcuate.platonic.brain_to_tts_bridge import _pin_gpu1_env

        _pin_gpu1_env()

    import gc
    import torch

    from arcuate.platonic.nullspace_word_stress import extract_talker_vocab_embeddings
    from arcuate.platonic.slot_isolated_tts import (
        _extract_real_slot_targets,
        fit_slot_isolated_prefix_chart,
        save_slot_prefix_chart,
    )

    t0 = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    prompts = list(CALIBRATION_PROMPTS_35B)
    if max_prompts is not None:
        if max_prompts < 8:
            raise ValueError(f"max_prompts must be >= 8 for CV, got {max_prompts}")
        prompts = prompts[: int(max_prompts)]

    labels = [str(p["affect"]) for p in prompts]

    if mock:
        mock_tap_path = Path(tap_file) if tap_file is not None else (out_root / "mock_calib_35b.stap")
        tap_data, slot_targets, e_open, e_close, vocab_embeddings = _synthesize_mock_stap_and_targets(
            prompts=prompts,
            tap_path=mock_tap_path,
            candidate_layers=candidate_layers,
            d_model=DEFAULT_STRATA_35B_D_MODEL,
            seed=seed,
        )
    else:
        if tap_file is not None and Path(tap_file).is_file():
            tap_data = read_strata_tap_file(tap_file)
        else:
            tap_data = harvest_strata_taps_from_server(
                strata_url=strata_url,
                prompts=prompts,
                tap_file=tap_file,
            )

        from arcuate.platonic.brain_to_tts_bridge import _load_real_qwen3_tts

        tts = _load_real_qwen3_tts(mem_fraction=mem_fraction)
        try:
            slot_targets, e_open, e_close = _extract_real_slot_targets(tts=tts, anchors=prompts)
            vocab_embeddings = extract_talker_vocab_embeddings(tts)
        finally:
            del tts
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    layer_states = extract_layer_states_from_tap(tap_data)
    first_layer = next(iter(layer_states.values()))
    n_tap_prompts = int(first_layer.shape[0])
    if n_tap_prompts != len(prompts):
        raise ValueError(
            f"STAP prompt count ({n_tap_prompts}) != calibration prompt count ({len(prompts)})"
        )

    proj_bin_path = out_root / "strata_35b_proj_bf16.bin"
    sel = select_best_35b_layer_and_export_proj(
        layer_states=layer_states,
        target_states=slot_targets,
        out_proj_path=proj_bin_path,
        rank_k=rank_k,
        labels=labels,
        seed=seed,
    )
    best_layer = int(sel["best_layer"])
    bf16_proj = sel["bf16_proj"]

    # Fit SlotIsolatedPrefixChart directly on exact simulated bf16 coordinates
    # matching what live Strata emits over /dev/shm.
    quantized_coords = simulate_strata_bf16_proj_cpu(layer_states[best_layer], bf16_proj)
    slot_chart = fit_slot_isolated_prefix_chart(
        brain_anchor_states=torch.from_numpy(quantized_coords),
        slot_targets=slot_targets,
        e_open=e_open,
        e_close=e_close,
        layer_brain=best_layer,
    )
    slot_chart_path = save_slot_prefix_chart(slot_chart, out_root / "slot_prefix_chart_35b.pt")

    nullspace_chart = fit_35b_nullspace_stress_chart(vocab_embeddings, rank=nullspace_rank)
    nullspace_path = out_root / "nullspace_stress_chart_35b.pt"
    torch.save(
        {
            "U_lex": nullspace_chart["U_lex"],
            "mu_vocab": nullspace_chart["mu_vocab"],
            "singular_values": nullspace_chart["singular_values"],
            "rank": nullspace_chart["rank"],
            "explained_variance_ratio": nullspace_chart["explained_variance_ratio"],
            "vocab_size": nullspace_chart["vocab_size"],
            "hidden_dim": nullspace_chart["hidden_dim"],
        },
        nullspace_path,
    )

    elapsed_s = float(time.perf_counter() - t0)
    metadata = {
        "mock": bool(mock),
        "strata_url": str(strata_url),
        "n_prompts": len(prompts),
        "tap_layers": [int(l) for l in tap_data.tap_layers],
        "d_model": int(sel["d_model"]),
        "rank_k": int(sel["rank_k"]),
        "nullspace_rank": int(nullspace_chart["rank"]),
        "proj_bytes": int(sel["n_bytes"]),
        "elapsed_s": elapsed_s,
    }
    bundle_path = save_35b_bundle(
        out_root / "strata_35b_bundle.pt",
        best_layer=best_layer,
        bf16_proj=bf16_proj,
        proj_matrix=sel["proj_matrix"],
        slot_chart=slot_chart,
        nullspace_chart=nullspace_chart,
        layer_metrics=sel["per_layer_metrics"],
        metadata=metadata,
    )

    metrics_payload = {
        **metadata,
        "best_layer": best_layer,
        "per_layer_metrics": {str(k): v for k, v in sel["per_layer_metrics"].items()},
        "slot_chart_wire_bytes": int(slot_chart.wire_packet_bytes),
        "nullspace_explained_variance_ratio": float(nullspace_chart["explained_variance_ratio"]),
        "artifacts": {
            "proj_bf16_bin": str(proj_bin_path),
            "slot_prefix_chart_pt": str(slot_chart_path),
            "nullspace_stress_chart_pt": str(nullspace_path),
            "bundle_pt": str(bundle_path),
        },
    }
    metrics_path = out_root / "calibration_metrics_35b.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Strata 35B Platonic calibrator."""
    parser = argparse.ArgumentParser(
        description="Calibrate Strata 35B bf16 latent projection & K=6 SlotIsolatedPrefixChart."
    )
    parser.add_argument("--mock", action="store_true", help="Run deterministic CPU mock calibration.")
    parser.add_argument(
        "--strata-url",
        type=str,
        default=DEFAULT_STRATA_URL,
        help="Offline Strata server URL (default: http://127.0.0.1:8011).",
    )
    parser.add_argument(
        "--tap-file",
        type=Path,
        default=None,
        help="Path to STRATA_TAP_FILE ('STAP') binary dump.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for calibrated artifacts (default: results/sprint10_13).",
    )
    parser.add_argument(
        "--candidate-layers",
        nargs="+",
        type=int,
        default=list(DEFAULT_CANDIDATE_LAYERS),
        help="Candidate transformer layers for mock/diagnostic evaluation.",
    )
    parser.add_argument("--rank-k", type=int, default=DEFAULT_STRATA_35B_RANK_K, help="bf16 tap rank.")
    parser.add_argument(
        "--nullspace-rank",
        type=int,
        default=DEFAULT_NULLSPACE_RANK,
        help="Lexical nullspace projector rank.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--mem-fraction", type=float, default=0.88, help="GPU-1 VRAM cap fraction.")
    parser.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        help="Optional cap on calibration prompts (e.g., 24 for quick smoke check).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Strata 35B calibration."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    summary = run_strata_35b_calibration(
        out_dir=args.out_dir,
        strata_url=args.strata_url,
        tap_file=args.tap_file,
        candidate_layers=args.candidate_layers,
        rank_k=args.rank_k,
        nullspace_rank=args.nullspace_rank,
        mock=args.mock,
        seed=args.seed,
        mem_fraction=args.mem_fraction,
        max_prompts=args.max_prompts,
    )
    print(json.dumps(summary, indent=2))
    return 0


__all__ = [
    "AFFECT_LABELS_35B",
    "CALIBRATION_PROMPTS_35B",
    "DEFAULT_CANDIDATE_LAYERS",
    "DEFAULT_EOS_TOKEN_IDS",
    "DEFAULT_NULLSPACE_RANK",
    "DEFAULT_OUT_DIR",
    "DEFAULT_STRATA_35B_D_MODEL",
    "DEFAULT_STRATA_35B_RANK_K",
    "DEFAULT_STRATA_URL",
    "STRATA_TAP_MAGIC",
    "STRATA_TAP_VERSION",
    "StrataTapData",
    "StrataTapRecord",
    "bf16_u16_to_f32",
    "extract_layer_states_from_tap",
    "f32_to_bf16_u16",
    "fit_35b_nullspace_stress_chart",
    "harvest_strata_taps_from_server",
    "load_35b_bundle",
    "main",
    "pool_strata_tap_sequences",
    "pool_tap_sequence",
    "read_strata_tap_file",
    "run_strata_35b_calibration",
    "save_35b_bundle",
    "select_best_35b_layer_and_export_proj",
    "simulate_strata_bf16_proj_cpu",
    "split_tap_records_by_prompt",
    "write_strata_tap_file",
]


if __name__ == "__main__":
    sys.exit(main())
