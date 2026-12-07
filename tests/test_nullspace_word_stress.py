"""CPU unit and end-to-end mock tests for `arcuate.platonic.nullspace_word_stress`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

from arcuate.platonic import nullspace_word_stress as nws


def test_word_stress_pairs_and_items_structure() -> None:
    """Verify 6 minimal pairs (12 items) with identical text and empty instruct per pair."""
    assert len(nws.WORD_STRESS_PAIRS) == 6
    assert len(nws.WORD_STRESS_ITEMS) == 12

    by_pair: dict[str, list[dict[str, str]]] = {}
    for item in nws.WORD_STRESS_ITEMS:
        assert item["instruct"] == ""
        assert item["target_side"] in ("early", "late")
        span = nws.locate_focus_word_char_span(item["text"], item["focus_word"])
        assert span[1] > span[0]
        by_pair.setdefault(item["pair_id"], []).append(item)

    assert len(by_pair) == 6
    for pair_id, pair_items in by_pair.items():
        assert len(pair_items) == 2, f"Expected 2 items for {pair_id}"
        early, late = pair_items[0], pair_items[1]
        if early["target_side"] != "early":
            early, late = late, early
        assert early["target_side"] == "early"
        assert late["target_side"] == "late"
        assert early["text"] == late["text"]
        assert early["focus_word"] != late["focus_word"]
        early_span = nws.locate_focus_word_char_span(early["text"], early["focus_word"])
        late_span = nws.locate_focus_word_char_span(late["text"], late["focus_word"])
        assert early_span[0] < late_span[0]


def test_lexical_nullspace_projector_orthogonality_f64_and_bf16() -> None:
    """Verify U_lex^T @ P_perp(delta) ~ 0, energy retention, and leakage drop."""
    rng = np.random.default_rng(7)
    dim = 2048
    rank = 128
    n_vocab = 600

    q_basis, _ = np.linalg.qr(rng.standard_normal((dim, rank + 4)))
    u_true = q_basis[:, :rank]
    u_orth = q_basis[:, rank]

    coeffs = rng.standard_normal((n_vocab, rank)) * np.linspace(4.0, 1.0, rank)[None, :]
    e_vocab = torch.from_numpy((coeffs @ u_true.T + rng.standard_normal((1, dim)) * 0.2).astype(np.float64))

    projector = nws.LexicalNullspaceProjector.fit_from_token_embeddings(e_vocab, rank=rank)
    assert tuple(projector.U_lex.shape) == (dim, rank)
    gram = projector.U_lex.T @ projector.U_lex
    assert torch.allclose(gram, torch.eye(rank, dtype=torch.float64), atol=1e-10)

    # Construct raw delta with equal energy in lexical subspace and orthogonal prosody axis.
    lex_part = projector.U_lex @ torch.linspace(-1.0, 1.0, rank, dtype=torch.float64)
    lex_part = lex_part / lex_part.norm()
    orth_part = torch.from_numpy(u_orth).to(torch.float64)
    delta_raw = 1.5 * orth_part + 1.5 * lex_part

    delta_proj = projector.project_stress_delta(delta_raw)
    assert delta_proj.dtype == torch.float64
    dot_u = projector.U_lex.T @ delta_proj
    assert float(dot_u.abs().max().item()) < 1e-12

    metrics = nws.LexicalNullspaceProjector.measure_lexical_orthogonality(
        delta_raw, delta_proj, projector.U_lex
    )
    assert metrics["max_dot_with_vocab"] < 1e-5
    assert metrics["max_dot_with_vocab_raw"] > 0.05
    assert 0.45 <= metrics["energy_kept_ratio"] <= 0.55
    assert metrics["raw_lexical_energy_ratio"] > 0.45
    assert metrics["proj_lexical_energy_ratio"] < 1e-20
    assert metrics["lexical_leakage_drop"] > 0.45
    assert metrics["lexical_leakage_reduction_ratio"] > 0.999999

    # Verify bfloat16 round-trip keeps tiny lexical dot product.
    delta_bf16 = delta_raw.to(torch.bfloat16)
    proj_bf16 = projector.project_stress_delta(delta_bf16)
    assert proj_bf16.dtype == torch.bfloat16
    dot_bf16 = projector.U_lex.float().T @ proj_bf16.float()
    assert float(dot_bf16.abs().max().item()) < 0.02


def test_targeted_word_stress_hook_only_perturbs_focus_span_during_prefill() -> None:
    """Verify hook modifies ONLY [span_start, span_end) during prefill and leaves decode untouched."""
    net = nws._MockTalkerPrefillNet(n_layers=6, hidden_dim=64)
    delta = torch.randn(64)
    layer_deltas = {1: delta, 3: delta * 0.5}
    focus_span = (10, 12)

    with nws.TargetedWordStressHookManager(
        net.layers, layer_deltas=layer_deltas, focus_span=focus_span, gain=0.6
    ) as mgr:
        applied, mean_delta, dec_ok = net.run_prefill_and_decode_probe(
            seed=11,
            seq_len=18,
            focus_span=focus_span,
            layer_indices=[1, 3],
        )

    assert mgr.prefill_calls == 2
    assert mgr.decode_calls == 2
    assert dec_ok == 1
    assert set(applied.keys()) == {1, 3}
    assert float(mean_delta.norm().item()) > 0.1


def test_locate_focus_word_token_span_fast_and_fallback() -> None:
    """Verify word-to-token alignment with both offset_mapping and decode fallback."""
    words = ["Deliver", "the", "blue", "folder", "to", "station", "four"]

    class _FastTok:
        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = True):
            offsets = []
            ids = []
            pos = 0
            for idx, w in enumerate(words):
                start = text.index(w, pos)
                end = start + len(w)
                offsets.append((start, end))
                ids.append(idx + 10)
                pos = end
            return {"input_ids": ids, "offset_mapping": offsets}

    class _SlowTok:
        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = True):
            return {"input_ids": list(range(len(words)))}

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(words[i] for i in ids)

    text = " ".join(words)
    assert nws.locate_focus_word_token_span(_FastTok(), text, "blue", prefix_len=9) == (11, 12)
    assert nws.locate_focus_word_token_span(_FastTok(), text, "four", prefix_len=9) == (15, 16)
    assert nws.locate_focus_word_token_span(_SlowTok(), text, "blue", prefix_len=9) == (11, 12)
    assert nws.locate_focus_word_token_span(_SlowTok(), text, "four", prefix_len=9) == (15, 16)


def test_mock_cli_36_wavs_orthogonality_contrast_and_lower_wer(tmp_path: Path) -> None:
    """Run CLI `--mock` and verify 36 WAVs, metrics JSON, orthogonality, contrast flip, and WER."""
    out_dir = tmp_path / "sprint6_9_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "arcuate.platonic.nullspace_word_stress",
            "--out-dir",
            str(out_dir),
            "--mock",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    metrics_path = out_dir / "sprint6_stress_metrics.json"
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert metrics["mock"] is True
    assert metrics["n_pairs"] == 6
    assert metrics["n_items"] == 12
    assert metrics["n_wavs_written"] == 36

    ortho = metrics["orthogonality"]
    assert ortho["max_dot_with_vocab"] < 1e-5
    assert ortho["lexical_leakage_reduction_ratio"] > 0.999
    assert ortho["mean_energy_kept_ratio"] > 0.35

    expected_arms = {
        "neutral_baseline",
        "unprojected_stress_raw",
        "nullspace_projected_stress",
    }
    assert set(metrics["arms"].keys()) == expected_arms

    total_wavs = 0
    for arm_name in expected_arms:
        arm_dir = out_dir / "wavs_sprint6_stress" / arm_name
        wavs = sorted(arm_dir.glob("*.wav"))
        assert len(wavs) == 12
        total_wavs += len(wavs)
        arm_row = metrics["arms"][arm_name]
        assert arm_row["n_items"] == 12
        for item_row in arm_row["items"]:
            assert item_row["instruct"] == ""
            wav_p = Path(item_row["wav_path"])
            assert wav_p.is_file()
            audio, sr = sf.read(str(wav_p), dtype="float32")
            assert sr == 24000
            assert len(audio) > int(0.8 * sr)
    assert total_wavs == 36

    raw_arm = metrics["arms"]["unprojected_stress_raw"]
    proj_arm = metrics["arms"]["nullspace_projected_stress"]
    neutral_arm = metrics["arms"]["neutral_baseline"]

    # Nullspace projection preserves lexical identity (strictly lower WER than raw unprojected stress).
    assert proj_arm["mean_wer"] < raw_arm["mean_wer"]
    assert proj_arm["mean_wer"] == 0.0
    assert raw_arm["mean_wer"] > 0.0
    assert metrics["comparison"]["wer_preserved_better"] is True

    # Contrast flips positive for early focus and negative for late focus.
    assert proj_arm["contrast_flip_acc"] == 1.0
    assert proj_arm["baseline_adjusted_contrast_flip_acc"] == 1.0
    assert proj_arm["early_mean_rms_contrast_db"] > 1.5
    assert proj_arm["late_mean_rms_contrast_db"] < -1.5
    assert proj_arm["early_mean_f0_contrast_hz"] > 10.0
    assert proj_arm["late_mean_f0_contrast_hz"] < -10.0
    assert proj_arm["contrast_flip_acc"] > neutral_arm["contrast_flip_acc"]
