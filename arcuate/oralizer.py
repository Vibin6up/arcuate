"""Speech oralizer and SpanGate-BC lead deduplicator for Project Arcuate."""

from __future__ import annotations

import re

_DIGITS: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)

_ONES: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)

_TENS: tuple[str, ...] = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)

_SCALES: tuple[tuple[int, str], ...] = (
    (1_000_000_000_000, "trillion"),
    (1_000_000_000, "billion"),
    (1_000_000, "million"),
    (1_000, "thousand"),
)

_TITLES: dict[str, str] = {
    "Dr": "Doctor",
    "Prof": "Professor",
    "Capt": "Captain",
    "Mx": "Mix",
    "Eng": "Engineer",
}

_TITLE_RE = re.compile(r"(?<!\w)(Dr|Prof|Capt|Mx|Eng)\.(?!\w)")

_HYPHEN_CODE_RE = re.compile(
    r"\b(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b"
)
_COMPACT_CODE_RE = re.compile(r"\b([A-Z]{1,4})(\d{2,6})\b")

_NUM_TOKEN = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

_PERCENT_RE = re.compile(rf"(?<![\w.])({_NUM_TOKEN})\s*%")

_SYMBOL_CURRENCY_RE = re.compile(
    rf"([$€£])\s*({_NUM_TOKEN})"
    r"(?:\s+(thousand|million|billion|trillion)\b)?"
)
_WORD_CURRENCY_RE = re.compile(
    rf"(?<![\w.])({_NUM_TOKEN})\s+(dollars?|cents?|euros?|pounds?)\b",
    re.IGNORECASE,
)

_CODE_CONTEXT_RE = re.compile(
    r"\b(code|pin|passcode|invoice|id|ext|extension|room|suite|gate|order|"
    r"ticket|flight|unit|apt|model|lot|ref|confirmation|verification|otp|"
    r"serial|number|no\.)"
    r"((?:\s+(?:is|was|are))?(?:\s*[:#=]\s*|\s+))(\d{4,6})\b",
    re.IGNORECASE,
)
_HASH_CODE_RE = re.compile(r"#(\d{3,6})\b")

_QTY_BEFORE_RE = re.compile(
    r"\b(?:about|around|roughly|nearly|almost|over|under|approximately|approx|"
    r"total|of|than|has|have|had|worth|costs?|costing|paid|pay|earned|earn|"
    r"spent|spend|served|serve|contains?|line)\s*$",
    re.IGNORECASE,
)
_QTY_AFTER_RE = re.compile(
    r"^\s*(?:dollars?|cents?|euros?|pounds?|percent|years?|months?|weeks?|"
    r"days?|hours?|hrs?|minutes?|mins?|seconds?|secs?|ms|hz|khz|mhz|ghz|"
    r"milliseconds?|microseconds?|hertz|kilohertz|megahertz|gigahertz|"
    r"meters?|m|km|feet|ft|inches?|miles?|kg|grams?|lbs?|pounds?|items?|"
    r"people|users?|customers?|tokens?|samples?|bytes?|kb|mb|gb|tb|"
    r"kilobytes?|megabytes?|gigabytes?|terabytes?|times?|"
    r"units?|points?|pages?|steps?|frames?)\b",
    re.IGNORECASE,
)

_GENERAL_NUM_RE = re.compile(rf"(?<![\w.])({_NUM_TOKEN})(?!\w|\.\d)")

# Conversational opener patterns for SpanGate-BC deduplication.
_MULTIWORD_OPENER_RE = re.compile(
    r"^(?:"
    r"(?:yes|yeah|sure(?:\s+thing)?|of\s+course|certainly|absolutely|okay|ok|"
    r"alright|well|hmm|hm|um|uh|so|right)[,.\s—:-]+)?(?:"
    r"let\s+me\s+(?:check|see|look(?:\s+(?:into|at|up))?|pull\s+that\s+up|"
    r"find\s+out|verify)(?:\s+(?:on\s+that|into\s+that|that(?:\s+up)?|"
    r"for\s+you))?|"
    r"let['’]?s\s+(?:see|check|take\s+a\s+look)(?:\s+(?:at\s+that|into\s+that))?|"
    r"(?:good|great)\s+question|"
    r"(?:one|just\s+a)\s+(?:moment|second|sec)|"
    r"(?:hang|hold)\s+on(?:\s+a\s+(?:second|moment|sec))?|"
    r"i['’]?d\s+be\s+happy\s+to\s+(?:check|help\s+with)\s+that"
    r")(?:\s*[,.;:\u2014-]+\s*|\s+|$)",
    re.IGNORECASE,
)

_SINGLE_DISCOURSE_OPENER_RE = re.compile(
    r"^(?:um+|uh+|er+|ah+|hmm+|hm+|well|so|okay|ok|alright|right|sure|yeah|yes)"
    r"\s*[,.;:\u2014-]+\s*",
    re.IGNORECASE,
)

_STALL_LEAD_HINT_RE = re.compile(
    r"\b(?:um+|uh+|hmm+|hm+|well|so|okay|ok|sure|let\s+me|let['’]?s|check|"
    r"looking|checking|finding|pulling|moment|second|hang\s+on|hold\s+on)\b",
    re.IGNORECASE,
)


def int_to_words(n: int) -> str:
    """Convert an integer to crisp space-separated English words without hyphens."""
    if n < 0:
        return f"minus {int_to_words(-n)}"
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        head = f"{_ONES[hundreds]} hundred"
        return head if rem == 0 else f"{head} {int_to_words(rem)}"

    for scale_val, scale_name in _SCALES:
        if n >= scale_val:
            major, rem = divmod(n, scale_val)
            head = f"{int_to_words(major)} {scale_name}"
            return head if rem == 0 else f"{head} {int_to_words(rem)}"
    return str(n)


def digits_to_words(digit_str: str) -> str:
    """Expand a sequence of digits into space-separated spoken digit words."""
    return " ".join(_DIGITS[int(ch)] for ch in digit_str if ch.isdigit())


def _year_to_words(year: int) -> str:
    """Speak a 4-digit calendar year naturally (e.g., 2026 -> twenty twenty six)."""
    if 2000 <= year <= 2009:
        return "two thousand" if year == 2000 else f"two thousand {_ONES[year - 2000]}"
    century, rem = divmod(year, 100)
    if rem == 0:
        return f"{int_to_words(century)} hundred"
    if rem < 10:
        return f"{int_to_words(century)} oh {_ONES[rem]}"
    return f"{int_to_words(century)} {int_to_words(rem)}"


def _decimal_to_words(num_str: str) -> str:
    """Convert an integer or decimal numeric string (commas allowed) into words."""
    clean = num_str.replace(",", "").strip()
    negative = clean.startswith("-")
    if negative:
        clean = clean[1:]
    prefix = "minus " if negative else ""

    if "." in clean:
        int_part, frac_part = clean.split(".", 1)
        int_words = int_to_words(int(int_part)) if int_part else "zero"
        frac_words = digits_to_words(frac_part)
        return f"{prefix}{int_words} point {frac_words}" if frac_words else f"{prefix}{int_words}"
    return f"{prefix}{int_to_words(int(clean))}"


def _expand_alphanum(token: str) -> str:
    """Expand an alphanumeric code like ZQ-749 into 'Z Q seven four nine'."""
    parts: list[str] = []
    for ch in token:
        if ch == "-":
            continue
        if ch.isalpha():
            parts.append(ch.upper())
        elif ch.isdigit():
            parts.append(_DIGITS[int(ch)])
    return " ".join(parts)


def _format_currency_amount(num_str: str, unit_singular: str, unit_plural: str, sub_singular: str, sub_plural: str) -> str:
    """Format a numeric currency value into spoken dollars/euros/pounds and cents."""
    clean = num_str.replace(",", "").strip()
    negative = clean.startswith("-")
    if negative:
        clean = clean[1:]
    prefix = "minus " if negative else ""

    if "." in clean:
        int_part, frac_part = clean.split(".", 1)
        whole = int(int_part) if int_part else 0
        cents_str = (frac_part + "00")[:2]
        cents = int(cents_str) if len(frac_part) <= 2 else None
        if cents is None:
            unit = unit_singular if whole == 1 else unit_plural
            return f"{prefix}{_decimal_to_words(clean)} {unit}"
        if whole == 0 and cents > 0:
            sub_unit = sub_singular if cents == 1 else sub_plural
            return f"{prefix}{int_to_words(cents)} {sub_unit}"
        unit = unit_singular if whole == 1 else unit_plural
        if cents == 0:
            return f"{prefix}{int_to_words(whole)} {unit}"
        sub_unit = sub_singular if cents == 1 else sub_plural
        return f"{prefix}{int_to_words(whole)} {unit} and {int_to_words(cents)} {sub_unit}"

    whole = int(clean)
    unit = unit_singular if whole == 1 else unit_plural
    return f"{prefix}{int_to_words(whole)} {unit}"


_TECH_ACRONYMS: frozenset[str] = frozenset(
    {
        "shm",
        "tts",
        "stt",
        "gpu",
        "cpu",
        "api",
        "url",
        "uri",
        "ssh",
        "cli",
        "ipc",
        "eot",
        "psh",
        "kv",
        "vad",
        "pcm",
        "db",
        "io",
        "rgb",
        "vram",
        "http",
        "sse",
        "ws",
        "pid",
        "uid",
        "gid",
        "fd",
        "id",
        "os",
        "fs",
        "rm",
        "ls",
        "cd",
        "cp",
        "mv",
        "gpt",
        "llm",
        "vlm",
        "moe",
    }
)

_UNIT_FORMS: dict[str, tuple[str, str]] = {
    "gib": ("gigabyte", "gigabytes"),
    "gb": ("gigabyte", "gigabytes"),
    "mib": ("megabyte", "megabytes"),
    "mb": ("megabyte", "megabytes"),
    "kib": ("kilobyte", "kilobytes"),
    "kb": ("kilobyte", "kilobytes"),
    "tib": ("terabyte", "terabytes"),
    "tb": ("terabyte", "terabytes"),
    "ms": ("millisecond", "milliseconds"),
    "us": ("microsecond", "microseconds"),
    "µs": ("microsecond", "microseconds"),
    "μs": ("microsecond", "microseconds"),
    "tok/s": ("token per second", "tokens per second"),
    "tokens/s": ("token per second", "tokens per second"),
    "tok/sec": ("token per second", "tokens per second"),
    "tokens/sec": ("token per second", "tokens per second"),
    "hz": ("hertz", "hertz"),
    "khz": ("kilohertz", "kilohertz"),
    "mhz": ("megahertz", "megahertz"),
    "ghz": ("gigahertz", "gigahertz"),
    "fps": ("frame per second", "frames per second"),
}

_LONG_FLAG_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\"'`]))--([a-zA-Z0-9][a-zA-Z0-9_-]*)(?:=([^\s,;\"'`)]+))?"
)
_SHORT_FLAG_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\"'`]))-([a-zA-Z]{1,3})(?=$|[\s.,;:)\"'`])"
)
_FILE_LINE_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\"'`]))((?:[a-zA-Z0-9_.-]+/)*[a-zA-Z_][a-zA-Z0-9_-]*)"
    r"\.(py|js|ts|tsx|jsx|rs|go|c|cc|cpp|h|hpp|json|yaml|yml|toml|md|txt|sh|"
    r"bash|zsh|html|css|sql|wav|pcm|log|cfg|ini|pt|pth|onnx|gguf|safetensors)"
    r"(?::(\d+))?(?=$|[\s.,;:)\"'`!?])"
)
_MODEL_ID_RE = re.compile(
    r"\b(?:"
    r"[A-Z][a-z]+[A-Za-z0-9.]*(?:-[A-Za-z0-9.]+)+|"
    r"(?:GPT|GLM|LLM|VLM|BERT|T5)-[A-Za-z0-9.]+(?:-[A-Za-z0-9.]+)*|"
    r"[A-Z][a-z]+\d+(?:\.\d+)?"
    r")\b"
)
_NUM_UNIT_RE = re.compile(
    rf"({_NUM_TOKEN})\s*"
    r"(GiB|GB|MiB|MB|KiB|KB|TiB|TB|ms|µs|μs|us|tok/s|tokens/s|tok/sec|tokens/sec|"
    r"GHz|MHz|kHz|Hz|fps)\b",
    re.IGNORECASE,
)
_STANDALONE_UNIT_RE = re.compile(
    r"\b(GiB|GB|MiB|MB|KiB|KB|TiB|TB|GHz|MHz|kHz|Hz)\b|"
    r"\b(tok/s|tokens/s|tok/sec|tokens/sec)\b|"
    r"(µs|μs)|"
    r"(?<![A-Za-z0-9_])(ms)(?![A-Za-z0-9_])"
)
_DOTTED_VERSION_RE = re.compile(r"\b(v?)(\d+(?:\.\d+){2,})\b", re.IGNORECASE)
_SNAKE_CASE_RE = re.compile(r"\b([a-z]+(?:_[a-z0-9]+)+)\b")


def _speak_flag_segment(segment: str) -> str:
    low = segment.lower()
    if low in _TECH_ACRONYMS:
        return " ".join(low)
    return segment


def _expand_model_segment(part: str) -> str:
    if part.upper() in _TECH_ACRONYMS:
        return " ".join(part.upper())
    # MoE shape e.g. 8x7B -> 8 by 7 B
    moe = re.fullmatch(r"(\d+)x(\d+)([Bb])", part)
    if moe:
        return f"{moe.group(1)} by {moe.group(2)} {moe.group(3).upper()}"
    # Active-parameter token e.g. A3B -> A 3 B
    active = re.fullmatch(r"([A-Z])(\d+)([A-Z])", part)
    if active:
        return f"{active.group(1)} {active.group(2)} {active.group(3)}"
    # Parameter count e.g. 35B -> 35 B
    param = re.fullmatch(r"(\d+(?:\.\d+)?)([Bb])", part)
    if param:
        return f"{param.group(1)} {param.group(2).upper()}"
    # Split camel/word-digit transitions e.g. Qwen4 -> Qwen 4, 4o -> 4 o
    tokens = re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", part)
    expanded: list[str] = []
    for tok in tokens:
        if tok.lower() in _TECH_ACRONYMS and tok.isupper():
            expanded.append(" ".join(tok))
        else:
            expanded.append(tok)
    return " ".join(expanded) if expanded else part


def _format_unit(unit_key: str, numeric_str: str | None = None) -> str:
    singular, plural = _UNIT_FORMS[unit_key.lower()]
    if numeric_str is None:
        return plural
    try:
        is_one = float(numeric_str.replace(",", "")) == 1.0
    except ValueError:
        is_one = False
    return singular if is_one else plural


def oralize_technical(text: str) -> str:
    """Verbalize CLI flags, model IDs, engineering units, and file:line refs for speech."""
    if not text or not text.strip():
        return ""

    out = text

    # 1. CLI flags (--platonic-shm -> dash dash platonic s h m, -v -> dash v)
    def _replace_long_flag(match: re.Match[str]) -> str:
        raw_flag, eq_val = match.groups()
        parts = [_speak_flag_segment(p) for p in re.split(r"[-_]+", raw_flag) if p]
        spoken = "dash dash " + " ".join(parts)
        if eq_val is not None:
            spoken = f"{spoken} equals {eq_val}"
        return spoken

    out = _LONG_FLAG_RE.sub(_replace_long_flag, out)
    out = _SHORT_FLAG_RE.sub(
        lambda m: "dash " + " ".join(m.group(1)),
        out,
    )

    # 2. File and file:line references (filename.py:120 -> filename dot py line 120)
    def _replace_file_line(match: re.Match[str]) -> str:
        raw_path, ext, line_no = match.groups()
        segments = raw_path.split("/")
        spoken_segments = [re.sub(r"[_-]+", " ", seg) for seg in segments if seg]
        if len(spoken_segments) > 1:
            head = " slash ".join(spoken_segments)
        else:
            head = spoken_segments[0] if spoken_segments else raw_path
        res = f"{head} dot {ext}"
        if line_no is not None:
            res = f"{res} line {line_no}"
        return res

    out = _FILE_LINE_RE.sub(_replace_file_line, out)

    # 3. Model identifiers (Qwen4-35B-A3B -> Qwen four thirty five B A three B)
    def _replace_model_id(match: re.Match[str]) -> str:
        token = match.group(0)
        parts = [_expand_model_segment(p) for p in token.split("-") if p]
        return " ".join(parts)

    out = _MODEL_ID_RE.sub(_replace_model_id, out)

    # 4. Dotted version numbers (v2.1.0 -> v two point one point zero)
    def _replace_version(match: re.Match[str]) -> str:
        prefix, ver = match.groups()
        parts = " point ".join(ver.split("."))
        return f"{prefix} {parts}".strip() if prefix else parts

    out = _DOTTED_VERSION_RE.sub(_replace_version, out)

    # 5. Numeric units and standalone units
    def _replace_num_unit(match: re.Match[str]) -> str:
        num_str, unit = match.groups()
        return f"{num_str} {_format_unit(unit, num_str)}"

    out = _NUM_UNIT_RE.sub(_replace_num_unit, out)

    def _replace_standalone_unit(match: re.Match[str]) -> str:
        unit = next(g for g in match.groups() if g is not None)
        return _format_unit(unit)

    out = _STANDALONE_UNIT_RE.sub(_replace_standalone_unit, out)

    # 6. Snake_case identifiers (first_clause_chars -> first clause chars)
    out = _SNAKE_CASE_RE.sub(lambda m: m.group(1).replace("_", " "), out)

    return oralize_for_speech(out, technical=False)


def oralize_for_speech(text: str, technical: bool = False) -> str:
    """Convert symbols, titles, currencies, percentages, and codes into spoken English."""
    if technical:
        return oralize_technical(text)
    if not text or not text.strip():
        return ""

    out = text

    # 1. Titles (Dr. -> Doctor, etc.)
    out = _TITLE_RE.sub(lambda m: _TITLES[m.group(1)], out)

    # 2. Alphanumeric codes (ZQ-749, BT-123, DF-539, B12)
    out = _HYPHEN_CODE_RE.sub(lambda m: _expand_alphanum(m.group(0)), out)
    out = _COMPACT_CODE_RE.sub(
        lambda m: _expand_alphanum(m.group(1) + m.group(2)),
        out,
    )

    # 3. Percentages (14.7% -> fourteen point seven percent)
    out = _PERCENT_RE.sub(
        lambda m: f"{_decimal_to_words(m.group(1))} percent",
        out,
    )

    # 4. Symbol currencies ($3,842, €50, £12.50)
    def _replace_symbol_currency(match: re.Match[str]) -> str:
        symbol, num_str, scale = match.groups()
        units = {
            "$": ("dollar", "dollars", "cent", "cents"),
            "€": ("euro", "euros", "cent", "cents"),
            "£": ("pound", "pounds", "penny", "pence"),
        }[symbol]
        if scale:
            return f"{_decimal_to_words(num_str)} {scale.lower()} {units[1]}"
        return _format_currency_amount(num_str, *units)

    out = _SYMBOL_CURRENCY_RE.sub(_replace_symbol_currency, out)

    # 5. Word currencies (3,842 dollars -> three thousand eight hundred forty two dollars)
    def _replace_word_currency(match: re.Match[str]) -> str:
        num_str, raw_unit = match.groups()
        unit_low = raw_unit.lower()
        if unit_low.startswith("dollar"):
            return _format_currency_amount(num_str, "dollar", "dollars", "cent", "cents")
        if unit_low.startswith("euro"):
            return _format_currency_amount(num_str, "euro", "euros", "cent", "cents")
        if unit_low.startswith("pound"):
            return _format_currency_amount(num_str, "pound", "pounds", "penny", "pence")
        val_words = _decimal_to_words(num_str)
        return f"{val_words} {unit_low}"

    out = _WORD_CURRENCY_RE.sub(_replace_word_currency, out)

    # 6. Explicit code/PIN context (e.g., "gate code is 8142", "Invoice 3361")
    out = _CODE_CONTEXT_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{digits_to_words(m.group(3))}",
        out,
    )
    out = _HASH_CODE_RE.sub(
        lambda m: f"number {digits_to_words(m.group(1))}",
        out,
    )

    # 7. Remaining numbers: quantities, decimals, years, or standalone 4-digit codes
    def _replace_general_number(match: re.Match[str]) -> str:
        token = match.group(1)
        if "," in token or "." in token or token.startswith("-"):
            return _decimal_to_words(token)

        if len(token) > 1 and token.startswith("0"):
            return digits_to_words(token)

        if len(token) == 4:
            before = out[: match.start()]
            after = out[match.end() :]
            if _QTY_BEFORE_RE.search(before) or _QTY_AFTER_RE.match(after):
                return int_to_words(int(token))
            val = int(token)
            if 1900 <= val <= 2099:
                return _year_to_words(val)
            return digits_to_words(token)

        return int_to_words(int(token))

    out = _GENERAL_NUM_RE.sub(_replace_general_number, out)

    # 8. Simple inline ampersand expansion
    out = re.sub(r"(?<=\s)&(?=\s)", "and", out)

    return re.sub(r"\s+", " ", out).strip()


def _normalize_for_overlap(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def deduplicate_lead_overlap(spoken_lead: str, first_oral_clause: str) -> str:
    """Strip redundant conversational openers from ``first_oral_clause`` (SpanGate-BC).

    When ``spoken_lead`` has already voiced an equivalent stall, filler, or
    conversational preface, leading openers such as ``"Sure, let me check"``,
    ``"Let me see"``, ``"Hmm,"``, ``"Well,"``, or ``"Okay,"`` are removed from
    ``first_oral_clause`` so the user never hears a doubled opener.
    """
    if not first_oral_clause:
        return first_oral_clause
    if not spoken_lead or not spoken_lead.strip():
        return first_oral_clause

    lead_norm = _normalize_for_overlap(spoken_lead)
    clause = first_oral_clause.strip()
    was_capitalized = bool(clause and clause[0].isalpha() and clause[0].isupper())

    # 1. Remove exact/near-exact shared lead prefix if present.
    if lead_norm:
        words = clause.split()
        lead_words = lead_norm.split()
        if len(words) >= len(lead_words) and lead_words:
            clause_prefix_norm = _normalize_for_overlap(" ".join(words[: len(lead_words)]))
            if clause_prefix_norm == lead_norm:
                clause = " ".join(words[len(lead_words) :]).lstrip(" ,.;:\u2014-")

    # 2. Strip redundant stall/conversational openers when lead already acted as stall/preface.
    lead_is_stall_or_preface = bool(_STALL_LEAD_HINT_RE.search(spoken_lead)) or len(
        lead_norm.split()
    ) <= 8
    if lead_is_stall_or_preface:
        while clause:
            m_multi = _MULTIWORD_OPENER_RE.match(clause)
            if m_multi:
                clause = clause[m_multi.end() :].lstrip(" ,.;:\u2014-")
                continue
            m_single = _SINGLE_DISCOURSE_OPENER_RE.match(clause)
            if m_single:
                clause = clause[m_single.end() :].lstrip(" ,.;:\u2014-")
                continue
            break

    clause = clause.strip()
    if not clause:
        return ""

    if was_capitalized and clause[0].isalpha() and clause[0].islower():
        clause = clause[0].upper() + clause[1:]
    return clause
