"""Architecture Alpha voice backend: DuetaSpan-7B Context Spanning + EIM-GD on GPU 1."""

from __future__ import annotations

import gc
from math import gcd
import os
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from arcuate.backends._psh_utils import (
    build_kinematic_vec,
    oralize_text,
    plan_psh_turn,
    push_pcm_frames_to_bus,
    synthesize_in_breath_frames,
)
from arcuate.backends.base import TurnResult, VoiceBackend
from arcuate.gpu_guard import enforce_gpu1, snapshot_resources
from arcuate.mimi_sr32 import decode_from_latent, load_mimi_sr32
from arcuate.os_maps import OSMAPSPrototypeBank, inject_os_maps_span

if TYPE_CHECKING:
    from arcuate.shm_bus import ShmAvatarBus

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONTEXTSPAN_DIR = _REPO_ROOT / "vendor" / "Context-Spanning"
if str(_CONTEXTSPAN_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTEXTSPAN_DIR))

MOSHI_UNGATED_REPO = "kyutai/moshiko-pytorch-bf16"
DUETASPAN_WEIGHTS_REPO = "mindlogicinc/context-spanning-7b"
DUETASPAN_WEIGHTS_FILE = "context_spanning_7b.pt"
DEFAULT_PREFETCH_VOICES: tuple[str, ...] = ("main", "f0", "m0")

CANONICAL_DUETASPAN_PROMPT = (
    "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way. "
    "You are moshi, a capable voice assistant who also handles any everyday request — looking things up, "
    "booking, weather, reminders, directions — competently; the role above is your warm manner and the "
    "area you know best, not the only thing you help with. The user speaks first. Listen to the whole "
    "question and answer it. Do not open with a greeting."
)

TARGET_SAMPLE_RATE = 24000
FRAME_RATE_HZ = 12.5
FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz
MAX_SPAN_BLOCK_TOKENS = 64
MAX_SPAN_TEXT_TOKENS = MAX_SPAN_BLOCK_TOKENS - 2  # reserve [SPAN_OPEN_ID, ..., SPAN_CLOSE_ID]


def _pin_gpu1_env() -> None:
    """Set GPU-1 isolation environment variables before torch is imported."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Python 3.14 lacks Python.h headers required by Triton/Inductor JIT on this host.
    os.environ.setdefault("NO_TORCH_COMPILE", "1")


def build_duetaspan_lm_kwargs(dep_q: int = 16) -> dict[str, Any]:
    """Return a fresh Moshi LM hyperparameter dict configured for DuetaSpan-7B."""
    from contextspan.moshi.models import loaders

    lm_kwargs = dict(loaders._lm_kwargs)
    lm_kwargs["dep_q"] = int(dep_q)
    return lm_kwargs


def chunk_span_token_ids(
    token_ids: Sequence[int],
    max_chunk_tokens: int = MAX_SPAN_TEXT_TOKENS,
) -> list[list[int]]:
    """Split text token ids so `[SPAN_OPEN_ID] + chunk + [SPAN_CLOSE_ID]` fits `<= 64` tokens."""
    if max_chunk_tokens <= 0:
        raise ValueError(f"max_chunk_tokens must be positive, got {max_chunk_tokens}")
    ids = [int(t) for t in token_ids]
    if not ids:
        return []
    return [ids[i : i + max_chunk_tokens] for i in range(0, len(ids), max_chunk_tokens)]


def _safe_snapshot() -> dict[str, Any]:
    """Read live resource telemetry without crashing if nvidia-smi is unavailable."""
    try:
        return snapshot_resources()
    except Exception:
        return {"gpu0_used_mib": 0, "gpu1_used_mib": 0, "host_mem_avail_mib": 0.0}


def _resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Convert audio array to contiguous mono float32 at `dst_sr`."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if int(src_sr) != int(dst_sr) and arr.size > 0:
        g = gcd(int(src_sr), int(dst_sr))
        arr = resample_poly(arr, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _load_audio_24k_mono(wav_path: str | Path) -> np.ndarray:
    """Load an audio file and resample to 24 kHz mono float32."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    return _resample_audio(audio, int(sr), TARGET_SAMPLE_RATE)


def _iter_80ms_frames(audio_24k: np.ndarray, pad_last: bool = True) -> list[np.ndarray]:
    """Slice 24 kHz mono audio into 1920-sample (80 ms) frames."""
    if audio_24k.size == 0:
        return []
    frames: list[np.ndarray] = []
    for start in range(0, audio_24k.size, FRAME_SAMPLES):
        chunk = audio_24k[start : start + FRAME_SAMPLES]
        if chunk.size < FRAME_SAMPLES:
            if not pad_last:
                break
            padded = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            padded[: chunk.size] = chunk
            chunk = padded
        frames.append(np.ascontiguousarray(chunk, dtype=np.float32))
    return frames


class ElasticInnerMonologueGuide:
    """Proposal 1 (EIM-GD): subword cursor-guided text logits + exact Spoken-Ledger tracker.

    Wraps ``LMGen.process_transformer_output`` (which runs in Python *outside*
    ``state.graphed_main`` and *before* ``state.graphed_depth``) without mutating
    CUDA-graphed buffers in-place.
    """

    def __init__(
        self,
        spm: Any,
        oralized_text: str,
        logit_bias: float = 0.0,
        max_pad_frames: int = 4,
        pad_ids: tuple[int, ...] = (0, 3),
    ) -> None:
        self.spm = spm
        self.oralized_text = (oralized_text or "").strip()
        self.target_ids: list[int] = (
            [int(t) for t in spm.encode(self.oralized_text)] if self.oralized_text else []
        )
        self.logit_bias = float(logit_bias)
        self.max_pad_frames = int(max_pad_frames)
        self.pad_ids: tuple[int, ...] = tuple(int(p) for p in pad_ids)

        self.cursor_idx: int = 0
        self.pad_run: int = 0
        self.emitted_ids: list[int] = []
        self.active: bool = True
        self._detach_fn: Callable[[], None] | None = None

    @property
    def is_finished(self) -> bool:
        """Return True once every target subword token has been emitted."""
        return self.cursor_idx >= len(self.target_ids)

    @property
    def spoken_ledger_text(self) -> str:
        """Decode the exact prefix of subwords actually spoken so far."""
        if not self.emitted_ids:
            return ""
        return str(self.spm.decode(self.emitted_ids)).strip()

    @property
    def unread_remainder(self) -> str:
        """Decode the exact suffix of subwords not yet spoken."""
        if self.cursor_idx >= len(self.target_ids):
            return ""
        return str(self.spm.decode(self.target_ids[self.cursor_idx :])).strip()

    def modify_logits(self, text_logits: Any) -> Any:
        """Return an out-of-place modified copy of ``text_logits`` enforcing cursor progression."""
        logits = text_logits.clone()
        text_card = int(logits.shape[-1])
        if text_card <= 4:
            return logits

        if self.cursor_idx < len(self.target_ids):
            nxt = self.target_ids[self.cursor_idx]
            nxt_val = text_logits[..., nxt].clone() if 0 <= nxt < text_card else None
            logits[..., 4:] = -1e9
            for sp_tok in (1, 2):
                if sp_tok not in self.pad_ids:
                    logits[..., sp_tok] = -1e9
            if nxt_val is not None:
                bias = 50.0 if self.pad_run >= self.max_pad_frames else self.logit_bias
                logits[..., nxt] = nxt_val + bias
        else:
            logits[..., 4:] = -1e9
            for sp_tok in (1, 2):
                if sp_tok not in self.pad_ids:
                    logits[..., sp_tok] = -1e9
        return logits

    def observe_sampled_token(self, token_id: int) -> None:
        """Advance cursor when ``target_ids[cursor_idx]`` is sampled; otherwise increment pad run."""
        tok = int(token_id)
        if self.cursor_idx < len(self.target_ids):
            nxt = self.target_ids[self.cursor_idx]
            if tok == nxt:
                self.emitted_ids.append(tok)
                self.cursor_idx += 1
                self.pad_run = 0
                return
        self.pad_run += 1

    def attach(self, lm_gen: Any) -> Callable[[], None]:
        """Wrap ``lm_gen.process_transformer_output`` safely and return a detach callback."""
        orig_fn = lm_gen.process_transformer_output
        guide = self

        def _wrapped_process(
            transformer_out: Any,
            text_logits: Any,
            provided_: Any,
            target_: Any,
            model_input_position: int,
            target_position: int,
        ) -> Any:
            is_forced = bool(provided_[0, 0, 0].item()) if provided_ is not None else False
            logits_in = guide.modify_logits(text_logits) if (guide.active and not is_forced) else text_logits
            out = orig_fn(
                transformer_out,
                logits_in,
                provided_,
                target_,
                model_input_position,
                target_position,
            )
            if guide.active and not is_forced:
                sampled_tok: int | None = None
                state = getattr(lm_gen, "_streaming_state", None)
                if state is not None and hasattr(state, "cache"):
                    sampled_tok = int(state.cache[0, 0, target_position].item())
                elif out is not None:
                    sampled_tok = int(out[0, 0, 0].item())
                if sampled_tok is not None:
                    guide.observe_sampled_token(sampled_tok)
            return out

        lm_gen.process_transformer_output = _wrapped_process

        def _detach() -> None:
            if getattr(lm_gen, "process_transformer_output", None) is _wrapped_process:
                lm_gen.process_transformer_output = orig_fn

        self._detach_fn = _detach
        return _detach

    def detach(self) -> None:
        """Restore the original ``LMGen.process_transformer_output`` if attached."""
        if self._detach_fn is not None:
            self._detach_fn()
            self._detach_fn = None


def load_duetaspan_ungated(
    voice_name: str = "main",
    device: str = "cuda:0",
    mem_fraction: float = 0.88,
    prefetch_voices: Sequence[str] = DEFAULT_PREFETCH_VOICES,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Load DuetaSpan-7B, Mimi, SentencePiece, and voice prompts without gated repos."""
    _pin_gpu1_env()
    enforce_gpu1(mem_fraction)

    import sentencepiece
    import torch
    from huggingface_hub import hf_hub_download

    from contextspan.model import lora
    from contextspan.moshi.models import loaders
    from contextspan.moshi.models.lm import LMModel

    mimi_path = hf_hub_download(MOSHI_UNGATED_REPO, loaders.MIMI_NAME)
    spm_path = hf_hub_download(MOSHI_UNGATED_REPO, loaders.TEXT_TOKENIZER_NAME)
    ck_path = hf_hub_download(DUETASPAN_WEIGHTS_REPO, DUETASPAN_WEIGHTS_FILE)

    voice_names = list(dict.fromkeys([*prefetch_voices, voice_name]))
    voices: dict[str, torch.Tensor] = {}
    for v_name in voice_names:
        v_path = hf_hub_download(DUETASPAN_WEIGHTS_REPO, f"voices/{v_name}.pt")
        v_obj = torch.load(v_path, map_location="cpu", weights_only=False)
        voices[v_name] = v_obj["codes"].long()

    mimi = loaders.get_mimi(mimi_path, device=device)
    user_mimi = loaders.get_mimi(mimi_path, device=device)
    spm = sentencepiece.SentencePieceProcessor(spm_path)

    lm_kwargs = build_duetaspan_lm_kwargs(dep_q=16)
    with torch.device("meta"):
        lm = LMModel(device="meta", dtype=torch.bfloat16, **lm_kwargs)

    ckpt = torch.load(ck_path, map_location="cpu", weights_only=False, mmap=True)
    raw_sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt

    clean_keys = {k: k.replace("._orig_mod.", ".") for k in list(raw_sd.keys())}
    if any(ck.endswith(".lora_A") for ck in clean_keys.values()):
        meta = ckpt.get("lora") if isinstance(ckpt, dict) else None
        if not meta:
            raise ValueError(f"{ck_path} carries LoRA adapters but no 'lora': {{'r', 'alpha'}} entry")
        stub_sd = {ck: None for ck in clean_keys.values()}
        lora.wrap(lm, stub_sd, int(meta["r"]), float(meta["alpha"]))

    target_device = torch.device(device)
    streamed_sd: dict[str, torch.Tensor] = {}
    for orig_key, clean_key in clean_keys.items():
        tensor = raw_sd.pop(orig_key)
        streamed_sd[clean_key] = tensor.to(device=target_device, dtype=torch.bfloat16)
        del tensor

    del raw_sd
    del ckpt
    gc.collect()

    lm.load_state_dict(streamed_sd, assign=True)
    del streamed_sd
    gc.collect()

    lm.eval()
    return lm, mimi, user_mimi, spm, voices


def _extract_layer_metric(layer_obj: Any, *keys: str) -> float | None:
    """Extract a scalar float metric from a layer object or mapping."""
    for key in keys:
        val = layer_obj.get(key) if isinstance(layer_obj, Mapping) else getattr(layer_obj, key, None)
        if val is not None:
            return float(val)
    for container_name in ("stats", "metrics"):
        container = (
            layer_obj.get(container_name)
            if isinstance(layer_obj, Mapping)
            else getattr(layer_obj, container_name, None)
        )
        if isinstance(container, Mapping):
            for key in keys:
                val = container.get(key)
                if val is not None:
                    return float(val)
    return None


class AlphaDuetaSpanBackend(VoiceBackend):
    """Architecture Alpha: DuetaSpan-7B full-duplex Context Spanning voice backend."""

    def __init__(
        self,
        voice_name: str = "main",
        system_prompt: str = "You are a helpful, grounded, conversational voice assistant.",
        temp: float = 0.8,
        temp_text: float = 0.7,
        max_gen_seconds: float = 15.0,
        silence_tail_frames: int = 10,
        speech_rms_threshold: float = 0.005,
        mem_fraction: float = 0.88,
        canonical_prompt: bool = False,
        eim_gd: bool = False,
        oralize: bool = False,
        logit_bias: float = 0.0,
        max_pad_frames: int = 4,
        psh_controller: Any = None,
        mimi_sr32_ckpt: str | None = None,
        os_maps_bank_path: str | None = None,
        os_maps_lora_path: str | None = None,
        os_maps_strength: float = 0.35,
        woodbury_imprint_path: str | None = None,
        woodbury_scale: float = 1.0,
    ) -> None:
        self.voice_name = voice_name
        self.system_prompt = system_prompt
        self.temp = temp
        self.temp_text = temp_text
        self.max_gen_seconds = max_gen_seconds
        self.silence_tail_frames = silence_tail_frames
        self.speech_rms_threshold = speech_rms_threshold
        self.mem_fraction = mem_fraction
        self.canonical_prompt = canonical_prompt
        self.eim_gd = eim_gd
        self.oralize = oralize
        self.logit_bias = float(logit_bias)
        self.max_pad_frames = int(max_pad_frames)
        self.psh_controller = psh_controller
        self.mimi_sr32_ckpt = mimi_sr32_ckpt
        self.os_maps_bank_path = os_maps_bank_path
        self.os_maps_lora_path = os_maps_lora_path
        self.os_maps_strength = float(os_maps_strength)
        self.woodbury_imprint_path = woodbury_imprint_path
        self.woodbury_scale = float(woodbury_scale)

        self.device = "cuda:0"
        self.lm: Any = None
        self.mimi: Any = None
        self.user_mimi: Any = None
        self.spm: Any = None
        self.lm_gen: Any = None
        self.voices: dict[str, Any] = {}
        self._sil: Any = None
        self._sine: Any = None
        self._pending_exit_cb0: Any = None
        self._turn_ears: Any = None
        self.mimi_sr32: Any = None
        self._mimi_sr32_state: Any = None
        self.os_maps_bank: OSMAPSPrototypeBank | None = None
        self._cached_os_maps_bank: OSMAPSPrototypeBank | None = None
        self._active_os_maps_proto: dict[str, Any] | None = None
        self._woodbury_unfuse: Callable[[], None] | None = None
        self._woodbury_layers: dict[int, Any] | None = None

    @property
    def name(self) -> str:
        return "alpha_duetaspan"

    def load(self) -> None:
        """Load DuetaSpan-7B ungated onto GPU 1 and warm up CUDA graphs."""
        _pin_gpu1_env()
        enforce_gpu1(self.mem_fraction)
        import torch

        from contextspan.model import context_span_block as block
        from contextspan.model.sequence_convention import SILENCE_TOKENS, SINE_TOKENS, SPAN_CLOSE_ID, SPAN_OPEN_ID, TEXT_PAD
        from contextspan.moshi.models import LMGen

        self.lm, self.mimi, self.user_mimi, self.spm, self.voices = load_duetaspan_ungated(
            voice_name=self.voice_name,
            device=self.device,
            mem_fraction=self.mem_fraction,
        )
        self._load_sprint3_modules()

        frame_rate = float(self.mimi.frame_rate)
        sample_rate = int(self.mimi.sample_rate)
        gen_kwargs = {"sample_rate": sample_rate, "frame_rate": frame_rate}
        self.lm_gen = (
            LMGen(self.lm, device=self.device, use_sampling=False, **gen_kwargs)
            if self.temp <= 0
            else LMGen(
                self.lm,
                device=self.device,
                temp=self.temp,
                temp_text=self.temp_text,
                **gen_kwargs,
            )
        )
        self._sil = torch.tensor(SILENCE_TOKENS, device=self.device)[None, :, None]
        self._sine = torch.tensor(SINE_TOKENS, device=self.device)[None, :, None]

        # Warm up both single-step CUDA graphs and the batched block-prefill path.
        self.reset()
        with torch.no_grad():
            for _ in range(4):
                self.lm_gen.step(input_tokens=self._sine)
            block.prefill(
                self.lm_gen,
                [SPAN_OPEN_ID] + [TEXT_PAD] * 6 + [SPAN_CLOSE_ID],
                self._sil,
                self._sine,
            )
        self.reset()

    def _load_sprint3_modules(self) -> None:
        """Load optional Sprint-3 Mimi-SR32, OS-MAPS bank/LoRA, and Woodbury imprint when configured."""
        import torch

        if self.mimi_sr32_ckpt:
            self.mimi_sr32 = load_mimi_sr32(self.mimi_sr32_ckpt, device=self.device)
        if self.os_maps_bank_path:
            self.os_maps_bank = OSMAPSPrototypeBank.load(self.os_maps_bank_path, map_location="cpu")
            self._cached_os_maps_bank = self.os_maps_bank
        if self.os_maps_lora_path and self.lm is not None:
            from contextspan.model import lora

            ckpt = torch.load(self.os_maps_lora_path, map_location="cpu", weights_only=False)
            raw_sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            meta = ckpt.get("lora", {"r": 16, "alpha": 32.0}) if isinstance(ckpt, dict) else {"r": 16, "alpha": 32.0}
            clean_sd = {k.replace("._orig_mod.", "."): v for k, v in raw_sd.items()}
            for name in lora.adapted_layers(clean_sd):
                parent_name, _, attr = name.rpartition(".")
                parent = self.lm.get_submodule(parent_name) if parent_name else self.lm
                cur = getattr(parent, attr)
                if isinstance(cur, lora.LoRALinear):
                    with torch.no_grad():
                        cur.base.weight.data.add_((cur.lora_B @ cur.lora_A).to(cur.base.weight.dtype) * cur.scale)
                    setattr(parent, attr, cur.base)
            lora.wrap(self.lm, clean_sd, int(meta["r"]), float(meta["alpha"]))
            target_dev = next(self.lm.parameters()).device
            target_dtype = next(self.lm.parameters()).dtype
            converted = {
                k: v.to(device=target_dev, dtype=target_dtype) if isinstance(v, torch.Tensor) else v
                for k, v in clean_sd.items()
            }
            self.lm.load_state_dict(converted, strict=False)
        if self.woodbury_imprint_path and self.lm is not None:
            self.apply_woodbury_imprint(self.woodbury_imprint_path, scale=self.woodbury_scale)

    def apply_woodbury_imprint(
        self,
        path_or_map: str | Path | dict[int, Any],
        scale: float = 1.0,
    ) -> dict[str, Any]:
        """Fuse factored Woodbury null-space speech imprints into ``self.lm``.

        Clears any previously fused Woodbury update first so toggling scales or
        imprint maps on a single loaded 7B model never stacks duplicate updates.
        """
        if self.lm is None:
            raise RuntimeError("AlphaDuetaSpanBackend.lm must be loaded before apply_woodbury_imprint().")

        from arcuate.platonic.woodbury_speech_imprint import (
            fuse_woodbury_into_duetaspan,
            load_woodbury_imprint,
        )

        self.clear_woodbury_imprint()

        if isinstance(path_or_map, Mapping):
            layers_map: dict[int, Any] = dict(path_or_map)
        else:
            loaded = load_woodbury_imprint(path_or_map)
            if isinstance(loaded, tuple) and len(loaded) >= 1 and isinstance(loaded[0], Mapping):
                layers_map = dict(loaded[0])
            elif isinstance(loaded, Mapping):
                layers_map = dict(loaded)
            else:
                raise TypeError(
                    f"Unexpected return type from load_woodbury_imprint: {type(loaded)!r}"
                )

        scale_f = float(scale)
        fuse_result = fuse_woodbury_into_duetaspan(self.lm, layers_map, scale=scale_f)
        if isinstance(fuse_result, tuple) and len(fuse_result) == 2 and callable(fuse_result[0]):
            unfuse_fn, extra_stats = fuse_result
        elif callable(fuse_result):
            unfuse_fn, extra_stats = fuse_result, None
        else:
            raise TypeError(
                "fuse_woodbury_into_duetaspan must return an unfuse callable or (unfuse, stats) tuple."
            )

        self._woodbury_unfuse = unfuse_fn
        self._woodbury_layers = layers_map
        self.woodbury_scale = scale_f

        layer_indices = sorted(int(k) for k in layers_map.keys())
        bg_drifts = [
            m
            for idx in layer_indices
            if (m := _extract_layer_metric(layers_map[idx], "bg_drift_ratio", "drift_ratio")) is not None
        ]
        edit_reds = [
            m
            for idx in layer_indices
            if (
                m := _extract_layer_metric(
                    layers_map[idx],
                    "edit_reduction",
                    "edit_residual_reduction",
                    "residual_reduction",
                )
            )
            is not None
        ]

        summary: dict[str, Any] = {
            "num_layers": len(layer_indices),
            "layer_indices": layer_indices,
            "scale": scale_f,
            "mean_bg_drift_ratio": float(sum(bg_drifts) / len(bg_drifts)) if bg_drifts else 0.0,
            "mean_edit_reduction": float(sum(edit_reds) / len(edit_reds)) if edit_reds else 0.0,
        }
        if isinstance(extra_stats, Mapping):
            for key in ("num_layers", "layer_indices", "scale", "mean_bg_drift_ratio", "mean_edit_reduction"):
                if key in extra_stats:
                    summary[key] = extra_stats[key]
        return summary

    def clear_woodbury_imprint(self) -> None:
        """Unfuse any active Woodbury speech imprint and restore original weights."""
        unfuse = self._woodbury_unfuse
        try:
            if unfuse is not None:
                unfuse()
        finally:
            self._woodbury_unfuse = None
            self._woodbury_layers = None

    def set_os_maps_enabled(
        self,
        enabled: bool,
        bank_path: str | Path | None = None,
        strength: float | None = None,
    ) -> None:
        """Toggle OS-MAPS prototype bank injection on/off without reloading DuetaSpan-7B."""
        if strength is not None:
            self.os_maps_strength = float(strength)

        if not enabled:
            if self.os_maps_bank is not None:
                self._cached_os_maps_bank = self.os_maps_bank
            self.os_maps_bank = None
            self._active_os_maps_proto = None
            return

        if bank_path is not None:
            self.os_maps_bank_path = str(bank_path)
            bank = OSMAPSPrototypeBank.load(self.os_maps_bank_path, map_location="cpu")
            self._cached_os_maps_bank = bank
            self.os_maps_bank = bank
            return

        if self.os_maps_bank is not None:
            self._cached_os_maps_bank = self.os_maps_bank
            return

        if self._cached_os_maps_bank is not None:
            self.os_maps_bank = self._cached_os_maps_bank
            return

        if self.os_maps_bank_path:
            bank = OSMAPSPrototypeBank.load(self.os_maps_bank_path, map_location="cpu")
            self._cached_os_maps_bank = bank
            self.os_maps_bank = bank
            return

        raise ValueError(
            "Cannot enable OS-MAPS without a bank_path or previously configured os_maps_bank."
        )

    def reset(self) -> None:
        """Reset streaming caches for LMGen, Mimi instances, TurnEars, and Mimi-SR32."""
        self._mimi_sr32_state = None
        self._active_os_maps_proto = None
        if self._turn_ears is not None:
            self._turn_ears.reset()
        if self.lm_gen is None:
            return
        for mod in (self.lm_gen, self.mimi, self.user_mimi):
            if mod is None:
                continue
            try:
                mod._stop_streaming()
            except Exception:
                pass
            mod.streaming_forever(1)
        self._pending_exit_cb0 = None

    def _build_prefix_steps(self, tone: str, rate: str) -> list[tuple[Any, Any, Any]]:
        """Construct forced `(user_codes, agent_codes, text_token)` steps for voice + persona."""
        import torch

        from contextspan.model.sequence_convention import persona_prompt

        pad = int(self.lm_gen.zero_text_code)
        text_tok = lambda tok: torch.tensor([tok], dtype=torch.long, device=self.device)
        steps: list[tuple[Any, Any, Any]] = []

        voice_codes = self.voices.get(self.voice_name)
        if voice_codes is not None:
            vc = voice_codes.to(self.device)
            steps.extend((self._sine, vc[:, p][None, :, None], text_tok(pad)) for p in range(vc.shape[1]))
            steps.append((self._sine, self._sil, text_tok(pad)))

        if self.canonical_prompt:
            prompt_text = persona_prompt(CANONICAL_DUETASPAN_PROMPT)
        else:
            delivery_hint = ""
            if tone or rate:
                delivery_hint = f" Delivery style: tone={tone or 'neutral'}, rate={rate or 'normal'}."
            prompt_text = persona_prompt(f"{self.system_prompt}{delivery_hint}")

        prompt_ids = self.spm.encode(prompt_text)
        steps.extend((self._sine, self._sil, text_tok(int(t))) for t in prompt_ids)
        if prompt_ids:
            steps.append((self._sine, self._sil, text_tok(pad)))

        if (
            self.os_maps_lora_path is not None
            and self._active_os_maps_proto is not None
            and self._active_os_maps_proto.get("codes_8") is not None
        ):
            proto_codes = self._active_os_maps_proto["codes_8"].to(self.device)
            n_anchor = min(4, int(proto_codes.shape[1]))
            for p in range(n_anchor):
                steps.append((self._sine, proto_codes[:, p][None, :, None], text_tok(pad)))
        return steps

    def _decode_agent_audio(self, ac: Any) -> np.ndarray:
        """Decode agent Mimi codes to 24 kHz float32 PCM, applying Mimi-SR32 / OS-MAPS if loaded."""
        if self.mimi_sr32 is None and (
            self._active_os_maps_proto is None
            or self._active_os_maps_proto.get("latent") is None
            or self.os_maps_strength <= 0.0
        ):
            return self.mimi.decode(ac)[0, 0].detach().cpu().numpy().astype(np.float32)

        emb_8 = self.mimi.decode_latent(ac)
        if (
            self._active_os_maps_proto is not None
            and self._active_os_maps_proto.get("latent") is not None
            and self.os_maps_strength > 0.0
        ):
            emb_8 = inject_os_maps_span(
                emb_8,
                self._active_os_maps_proto["latent"],
                strength=self.os_maps_strength,
            )
        if self.mimi_sr32 is not None:
            if ac.shape[-1] == 1:
                emb_hat, _, self._mimi_sr32_state = self.mimi_sr32.step(
                    emb_8, state=self._mimi_sr32_state
                )
            else:
                emb_hat, _ = self.mimi_sr32(emb_8)
        else:
            emb_hat = emb_8
        return decode_from_latent(self.mimi, emb_hat)[0, 0].detach().cpu().numpy().astype(np.float32)

    def _step_audio_frame(
        self,
        user_pcm_frame: np.ndarray,
        text_token: Any = None,
    ) -> tuple[np.ndarray | None, int | None, Any, float]:
        """Run one 80 ms frame through `user_mimi.encode -> lm_gen.step -> mimi.decode`."""
        import torch

        from contextspan.model.sequence_convention import N_AUDIO_CB, SPAN_CLOSE_ID

        t0 = time.perf_counter()
        u = torch.as_tensor(user_pcm_frame, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
        encoded = self.user_mimi.encode(u)
        if text_token is not None:
            tok = self.lm_gen.step(input_tokens=encoded, text_token=text_token)
        else:
            tok = self.lm_gen.step(input_tokens=encoded)
        if tok is None:
            if self.device != "cpu" and torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.synchronize()
            return None, None, None, (time.perf_counter() - t0) * 1000.0

        text_token_out = int(tok[0, 0, 0])
        ac = tok[:, 1 : 1 + N_AUDIO_CB]
        if self._pending_exit_cb0 is not None:
            if text_token_out == SPAN_CLOSE_ID:
                ac = ac.clone()
                ac[:, 0, 0] = self._pending_exit_cb0
            self._pending_exit_cb0 = None

        agent_pcm = self._decode_agent_audio(ac)
        mimi_codes = ac[0, :, 0].detach().cpu().numpy().astype(np.int16)
        if self.device != "cpu" and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        return agent_pcm, text_token_out, mimi_codes, (time.perf_counter() - t0) * 1000.0

    def _inject_chunk(
        self,
        chunk_ids: list[int],
        prototype: dict[str, Any] | None = None,
    ) -> float:
        """Prefill one `<= 64`-token Context Span block and return wall-clock latency in ms."""
        import torch

        from contextspan.model import context_span_block as block
        from contextspan.model.sequence_convention import SPAN_CLOSE_ID, SPAN_OPEN_ID

        if prototype is not None:
            self._active_os_maps_proto = prototype

        ids = [SPAN_OPEN_ID] + chunk_ids + [SPAN_CLOSE_ID]
        self._pending_exit_cb0 = block.pending_exit_cb0(self.lm_gen)
        t0 = time.perf_counter()
        block.prefill(self.lm_gen, ids, self._sil, self._sine)
        if self.device != "cpu" and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def _run_canonical_ret_conditioning(
        self,
        silent_frame: np.ndarray,
        ret_token_id: int,
        frame_latencies_ms: list[float],
    ) -> None:
        """Ensure `<ret> -> 2 lead frames` context before injecting `<sos>...<eos>` spans."""
        import torch

        ret_seen = False
        for _ in range(6):
            _, tok_id, _, step_ms = self._step_audio_frame(silent_frame)
            frame_latencies_ms.append(step_ms)
            if tok_id == ret_token_id:
                ret_seen = True
                break
        if not ret_seen:
            ret_tok = torch.tensor([ret_token_id], dtype=torch.long, device=self.device)
            _, _, _, step_ms = self._step_audio_frame(silent_frame, text_token=ret_tok)
            frame_latencies_ms.append(step_ms)
        for _ in range(2):
            _, _, _, step_ms = self._step_audio_frame(silent_frame)
            frame_latencies_ms.append(step_ms)

    def synthesize_span_turn(
        self,
        case_id: str,
        user_prompt_wav: str | Path | None,
        brain_oral_text: str,
        tone: str,
        rate: str,
        out_wav_path: str | Path,
        shm_bus: ShmAvatarBus | None = None,
        barge_in_at_s: float | None = None,
        barge_in_wav: str | Path | None = None,
        predicted_wait_ms: float = 0.0,
        is_thinking: bool = False,
        speculative_lead: str | None = None,
        user_addendum: str | None = None,
        force_self_repair: bool = False,
    ) -> TurnResult:
        """Synthesize a grounded turn via DuetaSpan-7B Context Spanning (+ optional EIM-GD / PSH)."""
        if self.lm_gen is None or self.spm is None:
            raise RuntimeError("AlphaDuetaSpanBackend.load() must be called before synthesize_span_turn().")

        import torch

        from contextspan.model import prefix_prefill as prefix
        from contextspan.model.sequence_convention import RET_TOKEN_ID, SPAN_CLOSE_ID, SPAN_OPEN_ID, TEXT_PAD
        from arcuate.shm_bus import DialogueState

        snap_before = _safe_snapshot()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats(0)

        turn_t0 = time.perf_counter()
        self.reset()
        if self.os_maps_bank is not None:
            self._active_os_maps_proto = self.os_maps_bank.lookup(tone or "default", tone=tone or rate)

        frame_latencies_ms: list[float] = []
        span_prefill_latencies_ms: list[float] = []
        emitted_text_tokens: list[int] = []
        generated_chunks: list[np.ndarray] = []
        ttfa_ms: float | None = None
        floor_claim_ms: float | None = None
        barge_in_stop_latency_ms: float | None = None
        unread_remainder = ""
        spoken_ledger_text = ""

        barge_16k = np.zeros(0, dtype=np.float32)
        if barge_in_wav is not None and self._turn_ears is not None:
            try:
                b_wav, b_sr = sf.read(str(barge_in_wav), dtype="float32", always_2d=False)
                barge_16k = _resample_audio(b_wav, int(b_sr), 16000)
            except Exception:
                barge_16k = np.zeros(0, dtype=np.float32)

        raw_text = " ".join((brain_oral_text or "").strip().split())
        source_text = oralize_text(raw_text) if self.oralize else raw_text
        plan = plan_psh_turn(
            self.psh_controller,
            predicted_wait_ms=predicted_wait_ms,
            is_thinking=is_thinking,
            speculative_lead=speculative_lead,
            user_addendum=user_addendum,
            force_self_repair=force_self_repair,
            brain_oral_text=raw_text,
        )
        stall_text_spoken = (
            oralize_text(plan.stall_text) if (self.oralize and plan.stall_text) else plan.stall_text
        )

        guide: ElasticInnerMonologueGuide | None = None
        detach_guide: Callable[[], None] | None = None
        stall_spoken_prefix = ""

        with torch.no_grad():
            # 1. Forced voice + persona prefix.
            prefix.prefill_forced_steps(self.lm_gen, self._build_prefix_steps(tone=tone, rate=rate))

            # 2. Stream user prompt audio in 80 ms frames.
            if user_prompt_wav is not None:
                user_frames = _iter_80ms_frames(_load_audio_24k_mono(user_prompt_wav), pad_last=True)
            else:
                user_frames = [np.zeros(FRAME_SAMPLES, dtype=np.float32) for _ in range(2)]
            if len(user_frames) < 2:
                user_frames.extend(
                    [np.zeros(FRAME_SAMPLES, dtype=np.float32)] * (2 - len(user_frames))
                )

            for u_frame in user_frames:
                _, _, _, step_ms = self._step_audio_frame(u_frame)
                frame_latencies_ms.append(step_ms)

            post_user_t0 = time.perf_counter()
            silent_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            skip_tokens = {TEXT_PAD, 0, 1, 2, RET_TOKEN_ID, SPAN_OPEN_ID, SPAN_CLOSE_ID}

            # Optional Canonical <ret> -> 2 lead frames conditioning.
            if self.canonical_prompt:
                self._run_canonical_ret_conditioning(silent_frame, RET_TOKEN_ID, frame_latencies_ms)

            gaze_vec = build_kinematic_vec(gaze_aversion=plan.use_gaze_aversion, tone=tone)
            answer_k_vec = build_kinematic_vec(gaze_aversion=False, tone=tone)

            barge_turn_ears_cursor = 0

            def _should_halt_for_barge_in() -> bool:
                nonlocal barge_turn_ears_cursor
                elapsed_s = len(generated_chunks) / FRAME_RATE_HZ
                if barge_in_at_s is not None and elapsed_s >= barge_in_at_s:
                    return True
                if (
                    barge_in_at_s is None
                    and self._turn_ears is not None
                    and barge_16k.size >= barge_turn_ears_cursor + self._turn_ears.STEP_SAMPLES
                ):
                    step = self._turn_ears.STEP_SAMPLES
                    seg = barge_16k[barge_turn_ears_cursor : barge_turn_ears_cursor + step]
                    barge_turn_ears_cursor += step
                    hit, _ = self._turn_ears.detect_barge_in(seg)
                    return bool(hit)
                return False

            def _trigger_immediate_barge_in_halt() -> float:
                t_barge = time.perf_counter()
                if shm_bus is not None:
                    shm_bus.flush_on_barge_in()
                return (time.perf_counter() - t_barge) * 1000.0

            def _record_agent_frame(
                agent_pcm: np.ndarray | None,
                tok_id: int | None,
                mimi_codes: Any,
                step_ms: float,
                dialogue_state: DialogueState = DialogueState.SPEAKING_GROUNDED_ANSWER,
                kinematic_vec: np.ndarray | None = None,
                record_ttfa_from_ns: float | None = None,
            ) -> bool:
                nonlocal ttfa_ms
                frame_latencies_ms.append(step_ms)
                if agent_pcm is None:
                    return False
                generated_chunks.append(agent_pcm)
                if shm_bus is not None:
                    shm_bus.push_frame(
                        agent_pcm,
                        dialogue_state,
                        kinematic_vec=kinematic_vec,
                        mimi_codes=mimi_codes,
                    )
                if tok_id is not None and tok_id not in skip_tokens:
                    emitted_text_tokens.append(tok_id)
                rms = float(np.sqrt(np.mean(np.square(agent_pcm))))
                is_speech = rms >= self.speech_rms_threshold
                if ttfa_ms is None and is_speech and record_ttfa_from_ns is not None:
                    ttfa_ms = (time.perf_counter() - record_ttfa_from_ns) * 1000.0
                return is_speech

            # Optional PSH [in-breath] / stall / Levelt self-repair pivot frames.
            halted_during_stall = False
            if plan.stall_kind != "direct":
                for breath_frame in synthesize_in_breath_frames(
                    plan.in_breath_frames, psh_controller=self.psh_controller
                ):
                    if _should_halt_for_barge_in():
                        barge_in_stop_latency_ms = _trigger_immediate_barge_in_halt()
                        halted_during_stall = True
                        break
                    if floor_claim_ms is None:
                        floor_claim_ms = (time.perf_counter() - post_user_t0) * 1000.0
                    generated_chunks.append(breath_frame)
                    frame_latencies_ms.extend(
                        push_pcm_frames_to_bus(
                            breath_frame,
                            shm_bus=shm_bus,
                            dialogue_state=DialogueState.THINKING_RETRIEVING,
                            kinematic_vec=gaze_vec,
                        )
                    )

                if not halted_during_stall and stall_text_spoken:
                    if floor_claim_ms is None:
                        floor_claim_ms = (time.perf_counter() - post_user_t0) * 1000.0
                    stall_guide: ElasticInnerMonologueGuide | None = None
                    detach_stall: Callable[[], None] | None = None
                    try:
                        if self.eim_gd:
                            stall_guide = ElasticInnerMonologueGuide(
                                self.spm,
                                stall_text_spoken,
                                logit_bias=self.logit_bias,
                                max_pad_frames=self.max_pad_frames,
                            )
                            detach_stall = stall_guide.attach(self.lm_gen)
                        stall_ids = self.spm.encode(stall_text_spoken)
                        for s_chunk in chunk_span_token_ids(stall_ids, max_chunk_tokens=MAX_SPAN_TEXT_TOKENS):
                            span_prefill_latencies_ms.append(self._inject_chunk(s_chunk))
                        stall_max_frames = max(6, len(stall_ids) * (self.max_pad_frames + 1))
                        for _ in range(stall_max_frames):
                            if _should_halt_for_barge_in():
                                barge_in_stop_latency_ms = _trigger_immediate_barge_in_halt()
                                halted_during_stall = True
                                break
                            pcm_out, tok_id, mimi_codes, step_ms = self._step_audio_frame(silent_frame)
                            _record_agent_frame(
                                pcm_out,
                                tok_id,
                                mimi_codes,
                                step_ms,
                                dialogue_state=DialogueState.SPEAKING_FILLER_BACKCHANNEL,
                                kinematic_vec=gaze_vec,
                            )
                            if stall_guide is not None and stall_guide.is_finished:
                                break
                        stall_spoken_prefix = (
                            stall_guide.spoken_ledger_text if stall_guide is not None else stall_text_spoken
                        )
                    finally:
                        if detach_stall is not None:
                            detach_stall()

            # 3. Inject grounded answer in <= 64-token Context Span chunks.
            if halted_during_stall:
                unread_remainder = source_text
            else:
                text_ids = self.spm.encode(source_text)
                span_chunks = chunk_span_token_ids(text_ids, max_chunk_tokens=MAX_SPAN_TEXT_TOKENS)
                inject_t0 = time.perf_counter()

                try:
                    if self.eim_gd and source_text:
                        guide = ElasticInnerMonologueGuide(
                            self.spm,
                            source_text,
                            logit_bias=self.logit_bias,
                            max_pad_frames=self.max_pad_frames,
                        )
                        detach_guide = guide.attach(self.lm_gen)

                    for idx, chunk in enumerate(span_chunks):
                        prefill_ms = self._inject_chunk(chunk)
                        span_prefill_latencies_ms.append(prefill_ms)
                        if idx < len(span_chunks) - 1:
                            pcm_out, tok_id, mimi_codes, step_ms = self._step_audio_frame(silent_frame)
                            _record_agent_frame(
                                pcm_out,
                                tok_id,
                                mimi_codes,
                                step_ms,
                                dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER,
                                kinematic_vec=answer_k_vec if self.psh_controller is not None else None,
                                record_ttfa_from_ns=inject_t0,
                            )

                    # 4. Generate up to max_gen_seconds (or natural silence tail / immediate barge-in).
                    max_gen_frames = int(round(self.max_gen_seconds * FRAME_RATE_HZ))
                    heard_speech = ttfa_ms is not None
                    consecutive_silence = 0

                    for _ in range(max_gen_frames):
                        if _should_halt_for_barge_in():
                            barge_in_stop_latency_ms = _trigger_immediate_barge_in_halt()
                            break

                        pcm_out, tok_id, mimi_codes, step_ms = self._step_audio_frame(silent_frame)
                        is_speech = _record_agent_frame(
                            pcm_out,
                            tok_id,
                            mimi_codes,
                            step_ms,
                            dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER,
                            kinematic_vec=answer_k_vec if self.psh_controller is not None else None,
                            record_ttfa_from_ns=inject_t0,
                        )
                        if is_speech:
                            heard_speech = True
                            consecutive_silence = 0
                        elif (
                            heard_speech
                            and (tok_id is None or tok_id in skip_tokens)
                            and (guide is None or guide.is_finished)
                        ):
                            consecutive_silence += 1
                            if consecutive_silence >= self.silence_tail_frames:
                                break
                finally:
                    if detach_guide is not None:
                        detach_guide()

        total_synth_ms = (time.perf_counter() - turn_t0) * 1000.0
        audio_out = (
            np.concatenate(generated_chunks, axis=0).astype(np.float32, copy=False)
            if generated_chunks
            else np.zeros(0, dtype=np.float32)
        )
        out_path = Path(out_wav_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio_out, TARGET_SAMPLE_RATE, subtype="PCM_16")

        duration_s = float(audio_out.size) / float(TARGET_SAMPLE_RATE)
        if ttfa_ms is None:
            ttfa_ms = span_prefill_latencies_ms[0] if span_prefill_latencies_ms else total_synth_ms
        rtf = (total_synth_ms / 1000.0) / duration_s if duration_s > 0.0 else 0.0

        if guide is not None:
            answer_spoken = guide.spoken_ledger_text
            spoken_ledger_text = " ".join(p for p in (stall_spoken_prefix, answer_spoken) if p).strip()
            unread_remainder = guide.unread_remainder
            model_text_tokens = len(guide.emitted_ids)
        elif halted_during_stall:
            spoken_ledger_text = stall_spoken_prefix
            model_text_tokens = len(emitted_text_tokens)
        else:
            spoken_ledger_text = self.spm.decode(emitted_text_tokens).strip()
            model_text_tokens = len(emitted_text_tokens)

        snap_after = _safe_snapshot()
        torch_peak_mib = (
            torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
            if torch.cuda.is_available() and torch.cuda.is_initialized()
            else 0.0
        )
        peak_gpu1_vram_mib = max(torch_peak_mib, float(snap_after.get("gpu1_used_mib", 0.0)))
        host_ram_delta_mib = round(
            float(snap_before.get("host_mem_avail_mib", 0.0))
            - float(snap_after.get("host_mem_avail_mib", 0.0)),
            2,
        )

        return TurnResult(
            case_id=case_id,
            backend=self.name,
            wav_path=str(out_path),
            sample_rate=TARGET_SAMPLE_RATE,
            duration_s=duration_s,
            ttfa_ms=float(ttfa_ms),
            total_synth_ms=float(total_synth_ms),
            rtf=float(rtf),
            frame_latencies_ms=frame_latencies_ms,
            span_prefill_latencies_ms=span_prefill_latencies_ms,
            barge_in_stop_latency_ms=barge_in_stop_latency_ms,
            spoken_ledger_text=spoken_ledger_text,
            model_text_tokens=model_text_tokens,
            peak_gpu1_vram_mib=float(peak_gpu1_vram_mib),
            host_ram_delta_mib=float(host_ram_delta_mib),
            floor_claim_ms=floor_claim_ms,
            stall_kind=plan.stall_kind,
            self_repair_triggered=plan.self_repair_triggered,
            unread_remainder=unread_remainder,
        )

    def close(self) -> None:
        """Unload DuetaSpan-7B weights and release GPU-1 VRAM."""
        self.clear_woodbury_imprint()
        self.lm_gen = None
        self.lm = None
        self.mimi = None
        self.user_mimi = None
        self.spm = None
        self.voices = {}
        self._sil = None
        self._sine = None
        self._pending_exit_cb0 = None
        self._turn_ears = None
        self.mimi_sr32 = None
        self._mimi_sr32_state = None
        self.os_maps_bank = None
        self._cached_os_maps_bank = None
        self._active_os_maps_proto = None
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()


__all__ = [
    "AlphaDuetaSpanBackend",
    "CANONICAL_DUETASPAN_PROMPT",
    "DUETASPAN_WEIGHTS_FILE",
    "DUETASPAN_WEIGHTS_REPO",
    "ElasticInnerMonologueGuide",
    "MOSHI_UNGATED_REPO",
    "build_duetaspan_lm_kwargs",
    "chunk_span_token_ids",
    "load_duetaspan_ungated",
    "oralize_text",
]
