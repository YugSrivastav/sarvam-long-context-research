"""Frozen deterministic configuration-agnostic answer extraction for Sarvam-1 base completions.

Reads raw_model_answer verbatim without modifying raw generations or computing scores.
Applies structural stop-marker truncation and records explicit anomaly flags.
"""

import re

# Structural boundaries that indicate the base model has moved past the answer
STRUCTURAL_START_RE = re.compile(
    r"^(?:\[Document\b|\[N\s+\d|\[/?INST\]|\[end of text\]|</s>|<\|/?s\|>|Question\s*:|Answer\s*(?:\([^)]*\))?\s*:)",
    flags=re.IGNORECASE,
)

STRUCTURAL_SPLIT_RE = re.compile(
    r"(?:\n\s*\n|"
    r"\n\s*(?:\[Document\b|\[N\s+\d|\[/?INST\]|\[end of text\]|</s>|<\|/?s\|>|Question\s*:|Answer\s*(?:\([^)]*\))?\s*:)|"
    r"</s>|\[end of text\]|\[/INST\])",
    flags=re.IGNORECASE,
)


def _has_repetitive_loop(text: str) -> bool:
    """Detect degenerate repetitive phrase/comma loops (>=3 consecutive or repeated cycles)."""
    comma_parts = [p.strip().casefold() for p in text.split(",") if p.strip()]
    if len(comma_parts) >= 4:
        counts = {}
        for p in comma_parts:
            counts[p] = counts.get(p, 0) + 1
            if counts[p] >= 3:
                return True
    words = text.casefold().split()
    for n in (2, 3, 4):
        if len(words) < n * 3:
            continue
        ngram_counts = {}
        for i in range(len(words) - n + 1):
            ng = tuple(words[i : i + n])
            ngram_counts[ng] = ngram_counts.get(ng, 0) + 1
            if ngram_counts[ng] >= 3:
                return True
    return False


def extract_answer(raw_model_answer: str, generated_token_count: int) -> dict:
    """Deterministically extract concise answer span from raw completion without config dependence."""
    if raw_model_answer is None:
        raw_model_answer = ""

    flags = []
    normalized = raw_model_answer.replace("\r\n", "\n")
    leading_ws = normalized[: len(normalized) - len(normalized.lstrip(" \t\r\n"))]
    had_leading_newline = "\n" in leading_ws
    if had_leading_newline:
        flags.append("had_leading_newline")

    if int(generated_token_count) >= 64:
        flags.append("hit_max_token_limit")

    body = normalized.lstrip(" \t\r\n")
    if not body:
        flags.extend(["empty_generation", "empty_extraction"])
        return {
            "extracted_answer": "",
            "generated_token_count": int(generated_token_count),
            "extraction_flags": flags,
            "is_malformed_or_ambiguous": True,
        }

    if STRUCTURAL_START_RE.match(body):
        flags.extend(["starts_with_structural_marker", "empty_extraction"])
        return {
            "extracted_answer": "",
            "generated_token_count": int(generated_token_count),
            "extraction_flags": flags,
            "is_malformed_or_ambiguous": True,
        }

    m_split = STRUCTURAL_SPLIT_RE.search(body)
    if m_split:
        flags.append("truncated_at_structural_marker")
        span = body[: m_split.start()].strip()
    else:
        span = body.strip()

    if "\n" in span:
        flags.append("had_internal_newline")
        lines = [ln.strip() for ln in span.splitlines() if ln.strip()]
        span = lines[0] if lines else ""

    if not span:
        flags.append("empty_extraction")

    if len(span.split()) > 12 or len(span) > 120:
        flags.append("long_unstopped_span")

    if span and _has_repetitive_loop(span):
        flags.append("repetitive_loop")

    malformed = any(
        f in flags
        for f in (
            "empty_generation",
            "empty_extraction",
            "starts_with_structural_marker",
            "long_unstopped_span",
            "repetitive_loop",
        )
    )
    return {
        "extracted_answer": span,
        "generated_token_count": int(generated_token_count),
        "extraction_flags": flags,
        "is_malformed_or_ambiguous": malformed,
    }
