"""Answer Extraction Protocol v2 (configuration-agnostic across prompt variants A, B, C).

Preserves raw_model_answer verbatim and applies uniform deterministic rules
supporting English, Bengali, Hindi, and Tamil structural markers while:
  1. Stripping leading [/INST] / [INST] control tags before evaluating content.
  2. Stripping leading Answer labels if a legitimate answer follows.
  3. Detecting bracketed AND unbracketed synthetic document headers (e.g. Document dak-...).
  4. Treating long_unstopped_span (>12 words or >120 chars) strictly as a diagnostic flag
     rather than automatically classifying the output as malformed.

Does NOT modify src/answer_extraction.py or frozen v1 scores.
"""

import re

LEADING_INST_RE = re.compile(r"^(?:\[/?INST\]\s*)+", flags=re.IGNORECASE)

LEADING_ANSWER_LABEL_RE = re.compile(
    r"^(?:"
    r"Answer\s*(?:\([^)]*\))?\s*[:：]|"
    r"(?:বাংলায়\s+সংক্ষিপ্ত\s+উত্তর|সংক্ষিপ্ত\s+উত্তর|উত্তর\s*(?:\([^)]*\))?)\s*[:：ঃ]|"
    r"(?:हिन्दी\s+में\s+संक्षिप्त\s+उत्तर|हिंदी\s+में\s+संक्षिप्त\s+उत्तर|संक्षिप्त\s+उत्तर|उत्तर\s*(?:\([^)]*\))?)\s*[:：]|"
    r"(?:தமிழில்\s+சுருக்கமான\s+பதில்|சுருக்கமான\s+பதில்|பதில்\s*(?:\([^)]*\))?)\s*[:：]"
    r")\s*",
    flags=re.IGNORECASE,
)

# Structural boundaries that indicate non-answer metadata, doc headers, or new questions
_DOC_MARKER_CORE = (
    r"\[Document\b|"
    r"\[নথি\b|\[दस्तावेज़\b|\[ஆவணம்\b|"
    r"(?:Document|Documents)\s+(?:(?:dak|train|dev)-[A-Za-z0-9-]+|\d+\b)\s*:?|"
    r"(?:নথি|ডকুমেন্ট|दस्तावेज़|ஆவணம்)\s+(?:dak|train|dev)-[A-Za-z0-9-]+\s*:?|"
    r"(?:Documents|নথিসমূহ|दस्तावेज़|ஆவணங்கள்)\s*[:：ঃ]"
)

_QUESTION_CORE = (
    r"Question\s*[:：]|"
    r"প্রশ্ন\s*[:：ঃ]|"
    r"प्रश्न\s*[:：]|"
    r"கேள்வி\s*[:：]"
)

_ANSWER_CORE = (
    r"Answer\s*(?:\([^)]*\))?\s*[:：]|"
    r"(?:বাংলায়\s+সংক্ষিপ্ত\s+উত্তর|সংক্ষিপ্ত\s+উত্তর|উত্তর\s*(?:\([^)]*\))?)\s*[:：ঃ]|"
    r"(?:हिन्दी\s+में\s+संक्षिप्त\s+उत्तर|हिंदी\s+में\s+संक्षिप्त\s+उत्तर|संक्षिप्त\s+उत्तर|उत्तर\s*(?:\([^)]*\))?)\s*[:：]|"
    r"(?:தமிழில்\s+சுருக்கமான\s+பதில்|சுருக்கமான\s+பதில்|பதில்\s*(?:\([^)]*\))?)\s*[:：]"
)

_SPECIAL_END_CORE = (
    r"\[N\s+\d|\[end of text\]|</s>|<\|/?s\|>|<\|endoftext\|>|<\|eot_id\|>|\[/?INST\]"
)

STRUCTURAL_START_RE = re.compile(
    rf"^(?:{_DOC_MARKER_CORE}|{_QUESTION_CORE}|{_SPECIAL_END_CORE})",
    flags=re.IGNORECASE,
)

STRUCTURAL_SPLIT_RE = re.compile(
    rf"(?:"
    rf"\n\s*\n|"
    rf"\n\s*(?:{_DOC_MARKER_CORE}|{_QUESTION_CORE}|{_ANSWER_CORE}|{_SPECIAL_END_CORE}|Explanation\s*[:：])|"
    rf"</s>|\[end of text\]|<\|/?s\|>|<\|endoftext\|>|<\|eot_id\|>|\[/?INST\]|"
    rf"(?:Document|Documents)\s+(?:dak|train|dev)-[A-Za-z0-9-]+|"
    rf"(?:নথি|ডকুমেন্ট|दस्तावेज़|ஆவணம்)\s+(?:dak|train|dev)-[A-Za-z0-9-]+"
    rf")",
    flags=re.IGNORECASE,
)


def _has_repetitive_loop(text: str) -> bool:
    """Detect degenerate repetitive phrase/comma loops (>=3 consecutive or repeated cycles)."""
    comma_parts = [p.strip().casefold() for p in text.split(",") if p.strip()]
    if len(comma_parts) >= 4:
        counts: dict[str, int] = {}
        for p in comma_parts:
            counts[p] = counts.get(p, 0) + 1
            if counts[p] >= 3:
                return True
    words = text.casefold().split()
    for n in (2, 3, 4):
        if len(words) < n * 3:
            continue
        ngram_counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - n + 1):
            ng = tuple(words[i : i + n])
            ngram_counts[ng] = ngram_counts.get(ng, 0) + 1
            if ngram_counts[ng] >= 3:
                return True
    return False


def extract_answer_v2(raw_model_answer: str, generated_token_count: int) -> dict:
    """Deterministically extract concise answer span under Protocol v2."""
    if raw_model_answer is None:
        raw_model_answer = ""

    flags: list[str] = []
    normalized = raw_model_answer.replace("\r\n", "\n")
    leading_ws = normalized[: len(normalized) - len(normalized.lstrip(" \t\r\n"))]
    if "\n" in leading_ws:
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

    # 1. Strip leading [/INST] / [INST] control marker and preserve following answer text
    m_inst = LEADING_INST_RE.match(body)
    if m_inst:
        flags.append("stripped_leading_inst_marker")
        body = body[m_inst.end() :].lstrip(" \t\r\n")

    if not body:
        flags.append("empty_extraction")
        return {
            "extracted_answer": "",
            "generated_token_count": int(generated_token_count),
            "extraction_flags": flags,
            "is_malformed_or_ambiguous": True,
        }

    # 2. Strip leading Answer-prefix echo if followed by text
    m_ans = LEADING_ANSWER_LABEL_RE.match(body)
    if m_ans:
        flags.append("stripped_leading_answer_label")
        body = body[m_ans.end() :].lstrip(" \t\r\n")

    if not body:
        flags.append("empty_extraction")
        return {
            "extracted_answer": "",
            "generated_token_count": int(generated_token_count),
            "extraction_flags": flags,
            "is_malformed_or_ambiguous": True,
        }

    # 3. Reject if body starts directly with non-answer structural marker (e.g. [Document, Document dak-, Question:)
    if STRUCTURAL_START_RE.match(body):
        flags.extend(["starts_with_structural_marker", "empty_extraction"])
        return {
            "extracted_answer": "",
            "generated_token_count": int(generated_token_count),
            "extraction_flags": flags,
            "is_malformed_or_ambiguous": True,
        }

    # 4. Truncate at earliest structural boundary while preserving answer before it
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

    # 5. Diagnostic-only verbosity flag (does NOT trigger is_malformed_or_ambiguous in v2)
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
            "repetitive_loop",
        )
    )
    return {
        "extracted_answer": span,
        "generated_token_count": int(generated_token_count),
        "extraction_flags": flags,
        "is_malformed_or_ambiguous": malformed,
    }
