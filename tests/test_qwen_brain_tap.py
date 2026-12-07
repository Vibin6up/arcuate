"""CPU unit and end-to-end mock tests for `arcuate.platonic.qwen_brain_tap`."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from arcuate.platonic import qwen_brain_tap as qbt

_FORBIDDEN_NEUTRAL_SURFACE_WORDS: tuple[str, ...] = (
    "excited",
    "thrilled",
    "joy",
    "happy",
    "cheer",
    "whisper",
    "quiet",
    "quietly",
    "hush",
    "hushed",
    "secret",
    "murmur",
    "urgent",
    "urgently",
    "emergency",
    "hurry",
    "alarm",
    "warning",
    "immediately",
    "sad",
    "grief",
    "sorrow",
    "sorry",
    "tragic",
    "cry",
    "mourn",
    "heartbreak",
    "tears",
)


def test_public_symbols_and_corpus_counts() -> None:
    """Validate public exports, exact 120/16/80 counts, and per-item schemas."""
    assert qbt.DEFAULT_BRAIN_MODEL_ID == "Qwen/Qwen3-1.7B"
    assert qbt.build_sprint5_corpus is qbt.build_sprint5_Multimodal_corpus

    corpus = qbt.build_sprint5_Multimodal_corpus()
    assert set(corpus.keys()) >= {"anchors", "causal_tests", "bg_texts"}

    anchors = corpus["anchors"]
    causal_tests = corpus["causal_tests"]
    bg_texts = corpus["bg_texts"]

    assert len(anchors) == 120
    assert len(causal_tests) == 16
    assert len(bg_texts) == 80

    assert [item["idx"] for item in anchors] == list(range(120))
    anchor_counts = Counter(item["emotion"] for item in anchors)
    assert anchor_counts == {
        "neutral": 24,
        "excited": 24,
        "whisper": 24,
        "urgent": 24,
        "sad": 24,
    }
    for item in anchors:
        assert set(item.keys()) == {"idx", "text", "emotion", "instruct", "brain_prompt"}
        assert isinstance(item["text"], str) and item["text"].strip()
        assert isinstance(item["instruct"], str) and item["instruct"].strip()
        assert isinstance(item["brain_prompt"], str) and item["brain_prompt"].strip()

    causal_counts = Counter(item["emotion"] for item in causal_tests)
    assert causal_counts == {
        "excited": 4,
        "whisper": 4,
        "urgent": 4,
        "sad": 4,
    }
    case_ids = [item["case_id"] for item in causal_tests]
    assert len(set(case_ids)) == 16
    for item in causal_tests:
        assert set(item.keys()) == {
            "case_id",
            "text",
            "emotion",
            "oracle_instruct",
            "brain_prompt",
        }
        assert isinstance(item["text"], str) and item["text"].strip()
        assert isinstance(item["oracle_instruct"], str) and item["oracle_instruct"].strip()
        assert isinstance(item["brain_prompt"], str) and item["brain_prompt"].strip()

    assert all(isinstance(t, str) and t.strip() for t in bg_texts)


def test_strict_zero_overlap_and_neutral_causal_surface() -> None:
    """Verify strict zero overlap across splits and strictly neutral causal surface texts."""
    corpus = qbt.build_sprint5_corpus()
    anchors = corpus["anchors"]
    causal_tests = corpus["causal_tests"]
    bg_texts = corpus["bg_texts"]

    anchor_texts = {a["text"].strip().lower() for a in anchors}
    causal_texts = {c["text"].strip().lower() for c in causal_tests}
    bg_set = {b.strip().lower() for b in bg_texts}
    anchor_prompts = {a["brain_prompt"].strip().lower() for a in anchors}
    causal_prompts = {c["brain_prompt"].strip().lower() for c in causal_tests}

    assert len(anchor_texts) == 120
    assert len(causal_texts) == 16
    assert len(bg_set) == 80

    assert not (anchor_texts & causal_texts)
    assert not ((anchor_texts | causal_texts) & bg_set)
    assert not (anchor_prompts & causal_prompts)

    # Ensure zero cross-split substring leakage.
    for c_text in causal_texts:
        for a in anchors:
            assert c_text not in a["text"].lower()
            assert c_text not in a["brain_prompt"].lower()
        for bg in bg_set:
            assert c_text not in bg

    for a_text in anchor_texts:
        for c in causal_tests:
            assert a_text not in c["text"].lower()
            assert a_text not in c["brain_prompt"].lower()
        for bg in bg_set:
            assert a_text not in bg

    for bg in bg_set:
        for a in anchors:
            assert bg not in a["brain_prompt"].lower()
        for c in causal_tests:
            assert bg not in c["brain_prompt"].lower()

    # Neutral surface check on all 16 causal_tests texts.
    word_re = re.compile(r"[a-z]+")
    for item in causal_tests:
        surface = item["text"]
        assert "!" not in surface
        assert "?" not in surface
        tokens = set(word_re.findall(surface.lower()))
        leaked = tokens & set(_FORBIDDEN_NEUTRAL_SURFACE_WORDS)
        assert not leaked, f"Non-neutral token(s) {leaked} found in {surface!r}"


def test_mock_extract_and_cli_end_to_end(tmp_path: Path) -> None:
    """Run CLI `--mock` end-to-end and verify tensor shapes, cluster geometry, and lead-time stats."""
    out_path = tmp_path / "sprint5_platonic" / "brain_qwen3_states.pt"
    rc = qbt.main(["--out", str(out_path), "--mock"])
    assert rc == 0
    assert out_path.exists()

    saved = torch.load(out_path, map_location="cpu", weights_only=False)
    required_keys = {
        "anchor_states",
        "causal_states",
        "causal_token1_states",
        "lead_time_stats",
        "peak_vram_mib",
        "num_layers",
        "hidden_size",
        "model_id",
        "anchors",
        "causal_tests",
        "bg_texts",
    }
    assert required_keys <= set(saved.keys())

    assert saved["num_layers"] == 28
    assert saved["hidden_size"] == 2048
    assert saved["model_id"] == qbt.DEFAULT_BRAIN_MODEL_ID
    assert saved["peak_vram_mib"] == 0.0

    anchor_states = saved["anchor_states"]
    causal_states = saved["causal_states"]
    causal_tok1 = saved["causal_token1_states"]

    assert tuple(anchor_states.shape) == (120, 28, 2048)
    assert tuple(causal_states.shape) == (16, 28, 2048)
    assert tuple(causal_tok1.shape) == (16, 28, 2048)

    for tensor in (anchor_states, causal_states, causal_tok1):
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "cpu"
        assert torch.isfinite(tensor).all()

    # Check emotion cluster separability at mid-to-late layer (layer 19 ~68% depth).
    layer = 19
    a_norm = F.normalize(anchor_states[:, layer, :], dim=-1)
    emos = [a["emotion"] for a in saved["anchors"]]
    sim_mat = a_norm @ a_norm.T
    same_mask = torch.tensor(
        [[e1 == e2 and i != j for j, e2 in enumerate(emos)] for i, e1 in enumerate(emos)]
    )
    diff_mask = torch.tensor([[e1 != e2 for e2 in emos] for e1 in emos])
    assert sim_mat[same_mask].mean().item() > sim_mat[diff_mask].mean().item() + 0.50

    # Check Token-1 early-intent correlates strongly with full contextual state while remaining distinct.
    assert not torch.allclose(causal_tok1, causal_states)
    tok1_cos = F.cosine_similarity(
        causal_tok1[:, layer, :], causal_states[:, layer, :], dim=-1
    ).mean().item()
    assert tok1_cos > 0.90

    # Check lead_time_stats schema.
    lts = saved["lead_time_stats"]
    assert lts["mean_token1_ms"] > 0.0
    assert lts["mean_oral_tag_ms"] > lts["mean_token1_ms"]
    assert lts["mean_saved_ms"] == pytest.approx(lts["mean_oral_tag_ms"] - lts["mean_token1_ms"])
    assert lts["oral_tag_tokens_mean"] > 0.0


def test_real_extraction_hooks_and_sink_cpu_tiny_qwen3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise non-mock extraction hooks, '\\n' sink prepending, and Token-1 cache path on CPU."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
    )
    tiny_model = Qwen3ForCausalLM(cfg).eval()

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        chat_template = "mock_qwen3"

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            del tokenize, add_generation_prompt, enable_thinking
            return f"<|im_start|>user\n{messages[-1]['content']}<|im_end|>\n<|im_start|>assistant\n"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if text == "\n":
                return [10]
            # Deterministic small token sequence bounded within vocab_size=128.
            return [20 + (ord(ch) % 90) for ch in text[:12]]

        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return '<oral tone="excited" rate="fast">' if len(token_ids) >= 6 else "<oral"

    fake_tok = _FakeTokenizer()

    # Verify leading '\n' sink token is always placed at position 0.
    ids = qbt._build_brain_input_ids(fake_tok, "Hello world")
    assert ids.shape[0] == 1
    assert int(ids[0, 0].item()) == 10

    # Reduce corpus size slightly? No, 120 + 16 tiny 2-layer d=32 forwards take < 0.3s on CPU!
    monkeypatch.setattr("arcuate.gpu_guard.enforce_gpu1", lambda mem_fraction=0.88: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **kw: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: fake_tok)
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *a, **kw: tiny_model)

    # Keep CPU test independent of model.to(cuda) if torch_dtype/device_map kwargs were passed.
    out_path = tmp_path / "tiny_qwen3_states.pt"
    result = qbt.extract_qwen_brain_states(
        out_path=out_path,
        model_id="tiny-qwen3-cpu-test",
        mock=False,
        device="cpu",
    )
    assert out_path.exists()
    assert result["num_layers"] == 2
    assert result["hidden_size"] == 32
    assert tuple(result["anchor_states"].shape) == (120, 2, 32)
    assert tuple(result["causal_states"].shape) == (16, 2, 32)
    assert tuple(result["causal_token1_states"].shape) == (16, 2, 32)
    assert result["lead_time_stats"]["oral_tag_tokens_mean"] == pytest.approx(6.0)
    assert result["lead_time_stats"]["mean_saved_ms"] >= 0.0
    assert result["mock"] is False
