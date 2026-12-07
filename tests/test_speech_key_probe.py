"""CPU unit and end-to-end mock tests for `arcuate.platonic.probe_speech_key`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from arcuate.platonic import probe_speech_key as psk


def test_paired_corpus_counts_and_strict_disjointness() -> None:
    """Verify 120 paired items (90 train / 30 test) + 60 disjoint bg prompts."""
    corpus, bg_prompts = psk.build_paired_corpus()

    assert len(corpus) == 120
    assert len(bg_prompts) == 60

    train_items = [it for it in corpus if it.split == "train"]
    test_items = [it for it in corpus if it.split == "test"]
    assert len(train_items) == 90
    assert len(test_items) == 30

    for cat in ("factual", "if_bench", "expressive"):
        assert sum(1 for it in train_items if it.category == cat) == 30
        assert sum(1 for it in test_items if it.category == cat) == 10

    for it in corpus:
        assert it.sink == f"\n{it.raw}"
        assert it.raw and not it.raw.startswith("\n")

    train_raw = {it.raw.lower() for it in train_items}
    test_raw = {it.raw.lower() for it in test_items}
    bg_set = {p.lower() for p in bg_prompts}
    assert not (train_raw & test_raw)
    assert not ((train_raw | test_raw) & bg_set)

    # Also verify zero entity/subject string overlap across train and test factual/if_bench items.
    train_subjects = {
        it.raw.lower() for it in train_items if it.category in ("factual", "if_bench")
    }
    test_subjects = {
        it.raw.lower() for it in test_items if it.category in ("factual", "if_bench")
    }
    assert not (train_subjects & test_subjects)
    for tr in train_subjects:
        for te in test_subjects:
            assert tr not in te and te not in tr


def test_pin_gpu1_env_and_subprocess_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify GPU-1 pinning and that real `--stage all` runs extract stages in child subprocesses."""
    env = psk._pin_gpu1_env()
    for key, expected in (
        ("CUDA_VISIBLE_DEVICES", "1"),
        ("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        ("OMP_NUM_THREADS", "4"),
        ("MKL_NUM_THREADS", "4"),
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        ("NO_TORCH_COMPILE", "1"),
    ):
        assert env[key] == expected
        assert os.environ[key] == expected

    calls: list[tuple[str, str]] = []

    def _fake_subproc(stage: str, out_dir: Path, device: str, mem_fraction: float, seed: int) -> None:
        del device, mem_fraction, seed
        calls.append(("subprocess", stage))
        assert out_dir == tmp_path

    def _fake_analyze(out_dir: Path, seed: int = 42) -> dict[str, Any]:
        del seed
        calls.append(("analyze", str(out_dir)))
        return {}

    monkeypatch.setattr(psk, "_run_subprocess_stage", _fake_subproc)
    monkeypatch.setattr(psk, "analyze", _fake_analyze)

    rc = psk.main(["--stage", "all", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert calls == [
        ("subprocess", "extract_beta"),
        ("subprocess", "extract_alpha"),
        ("analyze", str(tmp_path)),
    ]


def test_mock_pipeline_end_to_end(tmp_path: Path) -> None:
    """Run full `--stage all --mock` pipeline on CPU and validate all output artifacts & metrics."""
    t0 = time.perf_counter()
    rc = psk.main(["--stage", "all", "--mock", "--out-dir", str(tmp_path)])
    elapsed_s = time.perf_counter() - t0
    assert rc == 0
    assert elapsed_s < 15.0

    beta_path = tmp_path / "beta_qwen3tts_states.pt"
    alpha_path = tmp_path / "alpha_duetaspan_states.pt"
    metrics_path = tmp_path / "platonic_probe_metrics.json"
    report_path = tmp_path / "PLATONIC_PROBE_REPORT.md"

    assert beta_path.exists()
    assert alpha_path.exists()
    assert metrics_path.exists()
    assert report_path.exists()

    beta_pt = torch.load(beta_path, map_location="cpu", weights_only=False)
    alpha_pt = torch.load(alpha_path, map_location="cpu", weights_only=False)

    assert tuple(beta_pt["raw_states"].shape) == (120, 24, 2048)
    assert tuple(beta_pt["sink_states"].shape) == (120, 24, 2048)
    assert tuple(alpha_pt["raw_states"].shape) == (120, 32, 4096)
    assert tuple(alpha_pt["sink_states"].shape) == (120, 32, 4096)
    assert tuple(alpha_pt["swiglu_keys_edit_l28"].shape) == (30, 11264)
    assert tuple(alpha_pt["swiglu_keys_bg_l28"].shape) == (60, 11264)
    assert tuple(alpha_pt["w_down_l28"].shape) == (4096, 11264)
    assert alpha_pt["woodbury_layers"] == [20, 24, 28, 30]

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["mock"] is True
    assert metrics["corpus_summary"] == {
        "n_total": 120,
        "n_train": 90,
        "n_test": 30,
        "n_bg": 60,
    }
    assert len(metrics["layer_sweep"]) == 25

    rvs = metrics["raw_vs_sink"]
    assert rvs["beta_pr_sink"] > rvs["beta_pr_raw"]
    assert rvs["alpha_pr_sink"] > rvs["alpha_pr_raw"]
    assert rvs["cka_sink_all"] > rvs["cka_raw_all"]

    expected_methods = {
        "shuffled_control",
        "centered_procrustes",
        "pca256_procrustes",
        "whitened_procrustes",
        "chain_via_512d_hub",
    }
    for direction in ("beta_to_alpha", "alpha_to_beta"):
        d_metrics = metrics["directions"][direction]
        assert set(d_metrics.keys()) == expected_methods
        shuf = d_metrics["shuffled_control"]
        for method in (
            "centered_procrustes",
            "pca256_procrustes",
            "whitened_procrustes",
            "chain_via_512d_hub",
        ):
            assert d_metrics[method]["top1_acc"] > 0.70
            assert d_metrics[method]["mean_cosine"] > 0.70
            assert d_metrics[method]["top1_acc"] > shuf["top1_acc"] + 0.40

    wb = metrics["woodbury_layer28"]
    w10 = wb["woodbury_lam10"]
    w0 = wb["unconstrained_lam0"]
    assert w10["edit_residual_reduction"] > 0.50
    assert w10["bg_drift_ratio"] < w0["bg_drift_ratio"]

    report_text = report_path.read_text(encoding="utf-8")
    assert "Sprint 4 Platonic Speech-LM Probe Report" in report_text
    assert "Woodbury (`lam=10.0`)" in report_text


def test_qwen3_tts_prefill_and_duetaspan_gating_hooks_cpu() -> None:
    """Verify Qwen3-TTS prefill input prep and DuetaSpan ActivationGating hook math on CPU."""
    from contextspan.model.sequence_convention import SILENCE_TOKENS, SINE_TOKENS
    from contextspan.moshi.modules.gating import ActivationGating

    # 1. Qwen3-TTS prefill preserves leading newline sink without merging into role header.
    dim = 16
    text_emb = nn.Embedding(200, dim)
    codec_emb = nn.Embedding(50, dim)

    talker = SimpleNamespace(
        device=torch.device("cpu"),
        get_text_embeddings=lambda: text_emb,
        get_input_embeddings=lambda: codec_emb,
        text_projection=nn.Identity(),
        get_rope_index=lambda attn: (torch.zeros((3, 1, attn.shape[1]), dtype=torch.long), None),
    )
    tcfg = SimpleNamespace(
        spk_id={"ryan": 7},
        codec_language_id={"english": 11},
        spk_is_dialect={"ryan": False},
        codec_think_id=1,
        codec_think_bos_id=2,
        codec_think_eos_id=3,
        codec_pad_id=4,
        codec_bos_id=5,
    )
    cfg = SimpleNamespace(
        tts_bos_token_id=10,
        tts_eos_token_id=11,
        tts_pad_token_id=12,
        talker_config=tcfg,
    )
    vocab_map = {"<|im_start|>": 1, "assistant": 2, "\n": 3, "France": 42}

    def _mock_tokenize(texts: list[str]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for t in texts:
            if t.startswith("<|im_start|>"):
                out.append(torch.tensor([[1, 2, 3, 99, 98, 97, 96, 95]], dtype=torch.long))
            elif t.startswith("\n"):
                out.append(torch.tensor([[vocab_map["\n"], vocab_map["France"]]], dtype=torch.long))
            else:
                out.append(torch.tensor([[vocab_map["France"]]], dtype=torch.long))
        return out

    mock_tts = SimpleNamespace(
        model=SimpleNamespace(talker=talker, config=cfg),
        _build_assistant_text=lambda t: f"<|im_start|>assistant\n{t}<|im_end|>\n<|im_start|>assistant\n",
        _tokenize_texts=_mock_tokenize,
    )

    emb_raw, mask_raw, pos_raw, target_raw = psk.prepare_qwen3_tts_talker_inputs(
        mock_tts, "France", speaker="ryan", language="English"
    )
    emb_sink, mask_sink, pos_sink, target_sink = psk.prepare_qwen3_tts_talker_inputs(
        mock_tts, "\nFrance", speaker="ryan", language="English"
    )
    assert emb_sink.shape[1] == emb_raw.shape[1] + 1
    assert target_raw == emb_raw.shape[1] - 3
    assert target_sink == emb_sink.shape[1] - 3
    assert mask_raw.shape[1] == emb_raw.shape[1]
    assert pos_raw.shape == (3, 1, emb_raw.shape[1])
    assert pos_sink.shape == (3, 1, emb_sink.shape[1])

    # 2. DuetaSpan stream assembly + ActivationGating SwiGLU key extraction hook.
    mock_lm = SimpleNamespace(num_codebooks=17, text_padding_token_id=3)
    mock_spm = SimpleNamespace(encode=lambda s: [10, 20, 30] if not s.startswith("\n") else [5, 10, 20, 30])
    sil_t = torch.tensor(SILENCE_TOKENS, dtype=torch.long)
    sine_t = torch.tensor(SINE_TOKENS, dtype=torch.long)
    seq = psk._build_duetaspan_text_sequence(mock_lm, mock_spm, "\nFrance", sil_t, sine_t, "cpu")
    assert tuple(seq.shape) == (1, 17, 4)
    assert seq[0, 0].tolist() == [5, 10, 20, 30]
    assert seq[0, 1:9, 0].tolist() == SILENCE_TOKENS
    assert seq[0, 9:17, 0].tolist() == SINE_TOKENS

    gating = ActivationGating(dim=16, dim_feedforward=64, activation=F.silu)
    captured_k: list[torch.Tensor] = []

    def _gating_hook(mod: nn.Module, args: tuple[Any, ...], _out: Any) -> None:
        h_in = F.linear(args[0], mod.linear_in.weight)
        h_in = h_in.view(h_in.shape[0], h_in.shape[1], 2, -1)
        k = mod.activation(h_in[..., 0, :]) * h_in[..., 1, :]
        captured_k.append(k[0, -1, :].detach())

    handle = gating.register_forward_hook(_gating_hook)
    try:
        x = torch.randn(1, 4, 16)
        y = gating(x)
    finally:
        handle.remove()

    assert len(captured_k) == 1
    expected_out = F.linear(captured_k[0].unsqueeze(0), gating.linear_out.weight)
    assert torch.allclose(y[0, -1, :], expected_out.squeeze(0), atol=1e-5)
