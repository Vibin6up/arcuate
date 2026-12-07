"""Unit tests for bimodal_splitter and oralize_technical."""

from __future__ import annotations

import pytest

from arcuate.bimodal_splitter import (
    ArtifactItem,
    BimodalChunk,
    StreamingBimodalSplitter,
    format_artifacts_for_discord,
    split_complete_response,
)
from arcuate.oralizer import oralize_for_speech, oralize_technical


def _stream_in_chunks(
    splitter: StreamingBimodalSplitter,
    text: str,
    chunk_size: int = 5,
) -> tuple[list[BimodalChunk], list[str], list[ArtifactItem]]:
    chunks: list[BimodalChunk] = []
    clauses: list[str] = []
    artifacts: list[ArtifactItem] = []
    for idx in range(0, len(text), chunk_size):
        ch = splitter.feed_delta(text[idx : idx + chunk_size])
        chunks.append(ch)
        clauses.extend(ch.oral_clauses)
        artifacts.extend(ch.artifacts)
    final = splitter.flush()
    chunks.append(final)
    clauses.extend(final.oral_clauses)
    artifacts.extend(final.artifacts)
    return chunks, clauses, artifacts


def test_first_clause_24_char_early_flush_and_word_safety() -> None:
    """First clause flushes immediately once >= 24 chars end at a safe word/punct boundary."""
    splitter = StreamingBimodalSplitter(first_clause_chars=24, min_clause_chars=36)

    c1 = splitter.feed_delta("Hello there, ")
    assert c1.oral_clauses == []
    assert not c1.is_final

    # "Hello there, I checked " is 23 chars -> still below 24 once trimmed.
    c2 = splitter.feed_delta("I checked ")
    assert c2.oral_clauses == []

    # Completing "the " pushes trimmed length to 26 chars (>= 24) and stops before "files".
    c3 = splitter.feed_delta("the files")
    assert len(c3.oral_clauses) == 1
    assert c3.oral_clauses[0] == "Hello there, I checked the"
    assert len(c3.oral_clauses[0]) >= 24
    assert c3.is_preface is False
    assert c3.is_final is False

    # Next clause obeys min_clause_chars=36 before flushing on sentence end.
    c4 = splitter.feed_delta(" yesterday.")
    assert c4.oral_clauses == []  # "files yesterday." is 16 chars < 36

    c5 = splitter.feed_delta(" Everything looks completely healthy right now.")
    assert len(c5.oral_clauses) == 1
    assert "files yesterday." in c5.oral_clauses[0]

    final = splitter.flush()
    assert final.is_final is True


def test_streaming_fenced_code_blocks_never_spoken() -> None:
    """Fenced code blocks stream silently into ArtifactItem(kind='code'/'command')."""
    text = (
        "Here is a quick helper function for your pipeline.\n"
        "```python\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "```\n"
        "You can call it directly from your tests."
    )
    splitter = StreamingBimodalSplitter()
    _, clauses, artifacts = _stream_in_chunks(splitter, text, chunk_size=4)
    spoken = " ".join(clauses)

    assert len(artifacts) == 1
    art = artifacts[0]
    assert art.kind == "code"
    assert art.language == "python"
    assert "def add(a: int, b: int) -> int:" in art.content
    assert "return a + b" in art.content
    assert art.artifact_id

    assert "```" not in spoken
    assert "def add" not in spoken
    assert "return a + b" not in spoken
    assert "python script" in spoken.lower()


def test_streaming_shell_fences_and_multiline_commands() -> None:
    """Shell fences and unfenced multi-line shell commands extract as kind='command'."""
    fenced_text = (
        "Run the verification suite now.\n"
        "```bash\n"
        "export CUDA_VISIBLE_DEVICES=1\n"
        "pytest tests/test_bimodal_splitter.py -q\n"
        "```\n"
        "Let me know the result."
    )
    spoken1, arts1 = split_complete_response(fenced_text)
    assert len(arts1) == 1
    assert arts1[0].kind == "command"
    assert arts1[0].language == "bash"
    assert "CUDA_VISIBLE_DEVICES=1" in arts1[0].content
    assert "CUDA_VISIBLE_DEVICES" not in spoken1
    assert "shell command" in spoken1.lower()

    unfenced_text = (
        "Use these commands in your terminal:\n"
        "$ cd /app\n"
        "$ pytest -q\n"
        "That will run everything."
    )
    splitter = StreamingBimodalSplitter()
    _, clauses2, arts2 = _stream_in_chunks(splitter, unfenced_text, chunk_size=5)
    spoken2 = " ".join(clauses2)
    assert len(arts2) == 1
    assert arts2[0].kind == "command"
    assert "$ cd /app" in arts2[0].content
    assert "$ pytest -q" in arts2[0].content
    assert "cd /app" not in spoken2
    assert "shell command" in spoken2.lower()


def test_single_prose_line_starting_with_python_not_swallowed() -> None:
    """Normal prose mentioning python must stay in the oral stream."""
    spoken, arts = split_complete_response("python is great for rapid speech prototyping.")
    assert arts == []
    assert spoken == "python is great for rapid speech prototyping."


def test_streaming_markdown_table_extracted_silently() -> None:
    """Markdown tables are suppressed from speech and stored as kind='table'."""
    text = (
        "Here are the latest benchmark timings:\n"
        "| Backend | TTFA | RTF |\n"
        "| --- | --- | --- |\n"
        "| Kokoro | 85 ms | 0.21 |\n"
        "| Mimi | 110 ms | 0.34 |\n"
        "Both meet the latency budget."
    )
    splitter = StreamingBimodalSplitter()
    _, clauses, artifacts = _stream_in_chunks(splitter, text, chunk_size=3)
    spoken = " ".join(clauses)

    assert len(artifacts) == 1
    assert artifacts[0].kind == "table"
    assert "| Backend | TTFA | RTF |" in artifacts[0].content
    assert "| Mimi | 110 ms | 0.34 |" in artifacts[0].content

    assert "|" not in spoken
    assert "---" not in spoken
    assert "Kokoro" not in spoken
    assert "table" in spoken.lower()


def test_urls_and_long_paths_extracted_without_character_reading() -> None:
    """URLs and filesystem paths are extracted into artifacts and replaced naturally."""
    text = (
        "Check [the Strata docs](https://docs.example.com/v1/stream?tab=sse) "
        "and inspect https://status.example.org/health. "
        "I also updated /workspace/hermes/config.yaml, "
        "~/.hermes/state.db, and /tmp/arcuate_bench.log."
    )
    splitter = StreamingBimodalSplitter()
    _, clauses, artifacts = _stream_in_chunks(splitter, text, chunk_size=4)
    spoken = " ".join(clauses)

    urls = [a for a in artifacts if a.kind == "url"]
    paths = [a for a in artifacts if a.kind == "path"]
    assert [u.content for u in urls] == [
        "https://docs.example.com/v1/stream?tab=sse",
        "https://status.example.org/health",
    ]
    assert urls[0].title == "the Strata docs"
    assert [p.content for p in paths] == [
        "/workspace/hermes/config.yaml",
        "~/.hermes/state.db",
        "/tmp/arcuate_bench.log",
    ]

    assert "https://" not in spoken
    assert "/workspace/" not in spoken
    assert "~/.hermes" not in spoken
    assert "/tmp/" not in spoken
    assert "link" in spoken.lower()
    assert "file path" in spoken.lower()


def test_rate_ratio_slashes_not_falsely_treated_as_paths() -> None:
    """Tokens like tok/s or and/or remain in spoken text without path extraction."""
    spoken, artifacts = split_complete_response(
        "Throughput reached 140 tok/s with and/or fallback enabled."
    )
    assert artifacts == []
    assert "140 tok/s" in spoken
    assert "and/or" in spoken


def test_protocol_tags_preface_think_suppression_and_oral_attrs() -> None:
    """<preface>, <think>, and <oral ...> tags parse across arbitrary delta splits."""
    stream = (
        "<preface>Checking your GPU memory.</preface>"
        "<think>Internal reasoning: check cuda:0 and never leak this token stream.</think>"
        '<oral tone="warm" rate="fast">'
        "Everything looks clear, and I wrote the patch to /tmp/fix_gpu.py for review."
        "</oral>"
    )
    splitter = StreamingBimodalSplitter()
    chunks, clauses, artifacts = _stream_in_chunks(splitter, stream, chunk_size=3)

    preface_chunks = [c for c in chunks if c.is_preface]
    assert len(preface_chunks) == 1
    assert preface_chunks[0].oral_clauses == ["Checking your GPU memory."]

    spoken = " ".join(clauses)
    assert "Internal reasoning" not in spoken
    assert "never leak" not in spoken
    assert "<oral" not in spoken
    assert "</oral>" not in spoken
    assert "<preface" not in spoken
    assert len(artifacts) == 1
    assert artifacts[0].kind == "path"
    assert artifacts[0].content == "/tmp/fix_gpu.py"


def test_unclosed_think_and_unclosed_fence_on_flush() -> None:
    """Unclosed <think> never leaks at flush; unclosed code fence finalizes as artifact."""
    s1 = StreamingBimodalSplitter()
    s1.feed_delta("Visible answer here. <think>Secret reasoning never closed")
    f1 = s1.flush()
    assert "Secret" not in " ".join(f1.oral_clauses)
    assert f1.is_final is True

    s2 = StreamingBimodalSplitter()
    c2 = s2.feed_delta("Here is the code:\n```python\nprint(42)")
    f2 = s2.flush()
    arts = [*c2.artifacts, *f2.artifacts]
    spoken = " ".join([*c2.oral_clauses, *f2.oral_clauses])
    assert len(arts) == 1
    assert arts[0].kind == "code"
    assert "print(42)" in arts[0].content
    assert "print(42)" not in spoken


def test_format_artifacts_for_discord() -> None:
    """Discord artifact formatter renders all 5 artifact kinds cleanly."""
    assert format_artifacts_for_discord([]) == ""

    items = [
        ArtifactItem(
            kind="code",
            title="python snippet",
            language="python",
            content="print('hi')",
            artifact_id="code-001",
        ),
        ArtifactItem(
            kind="command",
            title="Shell command",
            language="bash",
            content="pytest -q",
            artifact_id="command-002",
        ),
        ArtifactItem(
            kind="table",
            title="Table",
            language="markdown",
            content="| A | B |\n|---|---|\n| 1 | 2 |",
            artifact_id="table-003",
        ),
        ArtifactItem(
            kind="url",
            title="Docs",
            language="",
            content="https://example.com/docs",
            artifact_id="url-004",
        ),
        ArtifactItem(
            kind="path",
            title="oralizer.py",
            language="",
            content="/workspace/oralizer.py",
            artifact_id="path-005",
        ),
    ]
    md = format_artifacts_for_discord(items)
    assert "**python snippet**\n```python\nprint('hi')\n```" in md
    assert "**Shell command**\n```bash\npytest -q\n```" in md
    assert "**Table**\n| A | B |" in md
    assert "- [Docs](https://example.com/docs)" in md
    assert "- `/workspace/oralizer.py`" in md


def test_oralize_technical_flags_models_units_and_file_lines() -> None:
    """oralize_technical cleanly verbalizes flags, model IDs, units, and file:line refs."""
    flag_out = oralize_technical("Pass --platonic-shm and --max-tokens=512 with -v.")
    assert "dash dash platonic s h m" in flag_out
    assert "dash dash max tokens equals five hundred twelve" in flag_out
    assert "dash v" in flag_out

    model_out = oralize_technical("Benchmarking Qwen4-35B-A3B and Llama-3.1-8B.")
    assert "Qwen four thirty five B A three B" in model_out
    assert "Llama three point one eight B" in model_out

    unit_out = oralize_technical(
        "Used 2048 MiB and 16 GiB at 140 tok/s, 250 us, 12 µs, 15 ms, 48 kHz, 44100 Hz."
    )
    assert "two thousand forty eight megabytes" in unit_out
    assert "sixteen gigabytes" in unit_out
    assert "one hundred forty tokens per second" in unit_out
    assert "two hundred fifty microseconds" in unit_out
    assert "twelve microseconds" in unit_out
    assert "fifteen milliseconds" in unit_out
    assert "forty eight kilohertz" in unit_out
    assert "forty four thousand one hundred hertz" in unit_out

    # English pronoun "us" must never become "microseconds".
    pronoun_out = oralize_technical("Tell us the status.")
    assert pronoun_out == "Tell us the status."

    file_out = oralize_technical("Look at filename.py:120 and live_server.py:42.")
    assert "filename dot py line one hundred twenty" in file_out
    assert "live server dot py line forty two" in file_out

    # Backwards-compatible technical=True flag on oralize_for_speech.
    assert oralize_for_speech("Latency is 10 ms", technical=True) == "Latency is ten milliseconds"
    # Existing default behavior remains intact.
    assert oralize_for_speech("Code ZQ-749 costs $3,842 in 2026.") == (
        "Code Z Q seven four nine costs three thousand eight hundred forty two dollars in twenty twenty six."
    )


def test_strata_parser_preserves_code_fence_newlines_and_silent_blocks_drops_inline_fence() -> None:
    """ProtocolStreamParser preserves bash fences + filenames, and silent_blocks strips all code."""
    from arcuate.strata_client import OralClauseEvent, ProtocolStreamParser

    raw = (
        '<oral tone="warm" rate="normal">'
        'Sure! Save it as find_files.sh and run it.\n'
        '```bash\n'
        '#!/bin/bash\n'
        'read -p "Enter directory: " search_dir\n'
        'find "$search_dir" -type f -iname "*cat*"\n'
        '```\n'
        'This prompts you for a directory path.</oral>'
    )
    parser = ProtocolStreamParser()
    events = []
    for i in range(0, len(raw), 7):
        events.extend(parser.feed(content_chunk=raw[i : i + 7]))
    events.extend(parser.finish())

    oral_texts = [ev.text for ev in events if isinstance(ev, OralClauseEvent)]
    joined_events = "\n".join(oral_texts)
    assert "find_files.sh" in joined_events
    assert "find_files. sh" not in joined_events
    assert "```bash\n#!/bin/bash" in joined_events

    splitter = StreamingBimodalSplitter(silent_blocks=True)
    clauses: list[str] = []
    artifacts: list[ArtifactItem] = []
    for clause in oral_texts:
        res = splitter.feed_clause(clause)
        clauses.extend(res.oral_clauses)
        artifacts.extend(res.artifacts)
    tail = splitter.flush()
    clauses.extend(tail.oral_clauses)
    artifacts.extend(tail.artifacts)

    spoken = " ".join(clauses)
    assert len(artifacts) == 1
    assert artifacts[0].kind == "command"
    assert "#!/bin/bash" in artifacts[0].content
    assert "```" not in spoken
    assert "#!/bin/bash" not in spoken
    assert "search_dir" not in spoken
    assert "Sure! Save it as find_files.sh" in spoken
    assert "prompts you for a directory path" in spoken

    # Even if collapsed onto a single line, _INLINE_FENCE_RE still extracts & strips it silently.
    collapsed = (
        'Look at find_files.sh now. '
        '```bash #!/bin/bash read -p "Dir: " d find "$d" -type f ``` '
        'That finds matching files.'
    )
    sp2 = StreamingBimodalSplitter(silent_blocks=True)
    r2 = sp2.feed_clause(collapsed)
    t2 = sp2.flush()
    spoken2 = " ".join([*r2.oral_clauses, *t2.oral_clauses])
    arts2 = [*r2.artifacts, *t2.artifacts]
    assert len(arts2) == 1 and arts2[0].kind == "command"
    assert "```" not in spoken2 and "#!/bin/bash" not in spoken2
    assert "That finds matching files." in spoken2


def test_sanitize_spoken_meta_and_sentence_grouping() -> None:
    """Short exclamations stay grouped and emotion/thinking stage directions never leak."""
    from arcuate.strata_client import (
        OralClauseEvent,
        ProtocolStreamParser,
        StrataClient,
        sanitize_spoken_meta,
    )

    cleaned = sanitize_spoken_meta(
        "Sure! (speaking warmly) *warmly* [Vocal affect clue: sad] (in a calm tone) </oral> Here is the clear answer."
    )
    assert "speaking warmly" not in cleaned.lower()
    assert "vocal affect clue" not in cleaned.lower()
    assert "calm tone" not in cleaned.lower()
    assert "</oral>" not in cleaned.lower()
    assert "Sure! Here is the clear answer." == cleaned

    # Choppy 1-word opening like "Sure!" merges smoothly with its following sentence.
    parser = ProtocolStreamParser()
    raw = '<oral tone="warm" rate="normal">Sure! Here is how it works cleanly.</oral>'
    events = parser.feed(content_chunk=raw[:38])
    # First chunk ends right after "Sure! " -> should not flush "Sure!" in isolation!
    assert [ev.text for ev in events if isinstance(ev, OralClauseEvent)] == []
    events.extend(parser.feed(content_chunk=raw[38:]))
    events.extend(parser.finish())
    oral = [ev.text for ev in events if isinstance(ev, OralClauseEvent)]
    assert oral == ["Sure! Here is how it works cleanly."]

    # Verify history + fast chat_template_kwargs in StrataClient payload.
    client = StrataClient()
    payload = client._build_payload(
        user_text="What was my codename?",
        thinking=False,
        max_tokens=128,
        system_prompt=None,
        history=[{"role": "user", "content": "Remember Silver Falcon."}, {"role": "assistant", "content": "Got it."}],
    )
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert [m["role"] for m in payload["messages"]] == ["system", "user", "assistant", "user"]
