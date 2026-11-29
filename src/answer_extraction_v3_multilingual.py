"""Multilingual Answer Extraction Protocol v2+ (all 10 XQuAD-IN languages + English).

Non-destructive versioned extension of src/answer_extraction_v2.py (which remains frozen
for ablation_v3 / ablation_v3_validation reproducibility).

Supports identical extraction rules across English and all 10 target Indic scripts:
  bn (Bengali), gu (Gujarati), hi (Hindi), kn (Kannada), ml (Malayalam),
  mr (Marathi), or (Odia), pa (Punjabi), ta (Tamil), te (Telugu).

Handles:
  - Leading [INST] / [/INST] control markers (stripped cleanly when followed by content)
  - Localized Question and Answer labels across all 10 languages + English
  - Bracketed and unbracketed synthetic document headers (dak-..., train-..., dev-..., test-grp-...)
  - Unicode replacement characters (U+FFFD diagnostic flag `has_ufffd`)
  - Leading and internal newline normalization
  - Preservation of proper names, ordinary prose uses of document nouns, and source-form technical terms
  - Non-fatal `long_unstopped_span` diagnostic flag (>12 words or >120 chars)
  - Repetitive phrase/n-gram loop rejection (`repetitive_loop`)
"""

import re
import unicodedata

LEADING_INST_RE = re.compile(r"^(?:\[/?INST\]\s*)+", flags=re.IGNORECASE)

_ANS_PREFIX_PHRASES = (
    r"Answer\s*(?:\([^)]*\))?|"
    r"(?:বাংলায়\s+সংক্ষিপ্ত\s+উত্তর|সংক্ষিপ্ত\s+উত্তর|উত্তর\s*(?:\([^)]*\))?)|"
    r"(?:સંક્ષિપ્ત\s+ઉત્તર|ઉત્તર\s*(?:\([^)]*\))?)|"
    r"(?:हिन्दी\s+में\s+संक्षिप्त\s+उत्तर|हिंदी\s+में\s+संक्षिप्त\s+उत्तर|संक्षिप्त\s+उत्तर|उत्तर\s*(?:\([^)]*\))?)|"
    r"(?:ಸಂಕ್ಷಿಪ್ತ\s+ಉತ್ತರ|ಉತ್ತರ\s*(?:\([^)]*\))?)|"
    r"(?:ഹ്രസ്വമായ\s+ഉത്തരം|ഉത്തരം\s*(?:\([^)]*\))?)|"
    r"(?:संक्षिप्त\s+शब्दसमूह|उत्तर\s*(?:\([^)]*\))?)|"
    r"(?:ସଂକ୍ଷିପ୍ତ\s+ଉତ୍ତର|ଉତ୍ତର\s*(?:\([^)]*\))?)|"
    r"(?:ਸੰਖੇਪ\s+ਜਵਾਬ|ਜਵਾਬ\s*(?:\([^)]*\))?|ਉੱਤਰ\s*(?:\([^)]*\))?)|"
    r"(?:தமிழில்\s+சுருக்கமான\s+பதில்|சுருக்கமான\s+பதில்|பதில்\s*(?:\([^)]*\))?)|"
    r"(?:సంక్షిప్త\s+సమాధానం|సమాధానం\s*(?:\([^)]*\))?)"
)

LEADING_ANSWER_LABEL_RE = re.compile(
    rf"^(?:{_ANS_PREFIX_PHRASES})\s*[:：ঃ-]\s*",
    flags=re.IGNORECASE,
)

_DOC_WORDS = (
    r"Document|Documents|নথি|ডকুমেন্ট|নথিসমূহ|"
    r"દસ્તાવેજ|દસ્તાવેજો|दस्तावेज़|दस्तावेज|दस्तऐवज|"
    r"ದಾಖಲೆ|ದಾಖಲೆಗಳು|രേഖ|രേഖകൾ|ଦଲିଲ|ଦଲିଲଗୁଡ଼ିକ|"
    r"ਦਸਤਾਵੇਜ਼|ਦਸਤਾਵੇਜ|ஆவணம்|ஆவணங்கள்|పత్రం|పత్రాలు"
)

_DOC_PLURAL_HEADERS = (
    r"Documents|নথিসমূহ|દસ્તાવેજો|दस्तावेज़|दस्तावेज|"
    r"ದಾಖಲೆಗಳು|രേഖകൾ|दस्तऐवज|ଦଲିଲଗୁଡ଼ିକ|ਦਸਤਾਵੇਜ਼|ਦਸਤਾਵੇਜ|ஆவணங்கள்|పత్రాలు"
)

_DOC_ID_PAT = r"(?:dak|train|dev|test-grp)-[A-Za-z0-9-]+"

_DOC_MARKER_CORE = (
    rf"\[(?:{_DOC_WORDS})(?=\s|[:：\]-]|$)|"
    rf"(?:{_DOC_WORDS})\s+(?:{_DOC_ID_PAT}|\d+(?=\s|[:：]|$))\s*:?|"
    rf"(?:{_DOC_PLURAL_HEADERS})\s*[:：ঃ]"
)

_QUESTION_CORE = (
    r"(?:Question|প্রশ্ন|પ્રશ્ન|प्रश्न|ಪ್ರಶ್ನೆ|ചോദ്യം|ପ୍ରଶ୍ନ|ਸਵਾਲ|ਪ੍ਰਸ਼ਨ|கேள்வி|ప్రశ్న)\s*[:：ঃ]"
)

_ANSWER_CORE = rf"(?:{_ANS_PREFIX_PHRASES})\s*[:：ঃ]"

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
    rf"(?:{_DOC_WORDS})\s+{_DOC_ID_PAT}"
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


def extract_answer_v3_multilingual(raw_model_answer: str | None, generated_token_count: int) -> dict:
    """Deterministically extract concise answer span across English and all 10 Indic languages."""
    if raw_model_answer is None:
        raw_model_answer = ""

    flags: list[str] = []
    if "\ufffd" in raw_model_answer:
        flags.append("has_ufffd_raw")

    normalized = unicodedata.normalize("NFC", raw_model_answer).replace("\r\n", "\n")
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

    # 1. Strip leading [INST] / [/INST] control markers while preserving answer text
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

    # 2. Strip leading localized Answer label if substantive text follows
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

    # 3. Reject if body opens directly with synthetic doc/question/end markers
    if STRUCTURAL_START_RE.match(body):
        flags.extend(["starts_with_structural_marker", "empty_extraction"])
        return {
            "extracted_answer": "",
            "generated_token_count": int(generated_token_count),
            "extraction_flags": flags,
            "is_malformed_or_ambiguous": True,
        }

    # 4. Truncate at earliest structural continuation boundary while keeping prior answer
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

    if "\ufffd" in span:
        flags.append("has_ufffd_extracted")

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
