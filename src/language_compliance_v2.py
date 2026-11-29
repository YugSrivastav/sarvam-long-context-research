"""Frozen Language-Compliance Measurement per evaluation_criteria_v2.md.

Classifies extracted_answer cleanly using a per-example passage-grounded
allowlist (digits, Roman numerals, scientific symbols, and verbatim in-passage
or in-question/gold ASCII tokens) so valid numbers, names, and technical terms
are preserved rather than falsely flagged as English drift.
"""

import re
import unicodedata

TARGET_RANGES = {
    "bn": (0x0980, 0x09FF),
    "hi": (0x0900, 0x097F),
    "ta": (0x0B80, 0x0BFF),
}

ROMAN_NUMERALS_UPPER = {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"}
SCIENTIFIC_SYMBOLS_CF = {"t", "b", "d", "km", "kg", "cm", "mm", "ph"}


def build_example_allowlist(question: str, evidence_passage: str, gold_answer: str) -> tuple[set[str], set[str]]:
    """Build case-folded ASCII token allowlist + verbatim non-ASCII scientific chars from source text."""
    combined = f"{question} {evidence_passage} {gold_answer}"
    ascii_allow = set(SCIENTIFIC_SYMBOLS_CF)
    for tok in re.findall(r"[A-Za-z]+", combined):
        ascii_allow.add(tok.casefold())

    # Allow specific non-target technical letters present verbatim in passage (e.g. Greek gamma/delta)
    extra_letters = {
        ch
        for ch in combined
        if unicodedata.category(ch).startswith("L") and not ("A" <= ch <= "Z" or "a" <= ch <= "z")
    }
    return ascii_allow, extra_letters


def classify_language_compliance(
    extracted_answer: str,
    lang_code: str,
    question: str,
    evidence_passage: str,
    gold_answer: str,
) -> dict:
    """Return mutually exclusive language-compliance category and strict boolean flag."""
    if not extracted_answer or not extracted_answer.strip():
        return {
            "compliance_category": "empty_or_rejected",
            "compliance_subtype": "empty",
            "is_language_compliant": False,
            "has_target_indic": False,
            "has_other_non_target_script": False,
            "ascii_alpha_token_count": 0,
            "unprompted_ascii_token_count": 0,
            "unprompted_ascii_tokens": [],
        }

    lo, hi = TARGET_RANGES[lang_code]
    ascii_allow, extra_letters = build_example_allowlist(question, evidence_passage, gold_answer)

    has_ufffd = "\ufffd" in extracted_answer
    has_target_indic = False
    has_other_non_target = has_ufffd

    for ch in extracted_answer:
        if not unicodedata.category(ch).startswith("L"):
            continue
        cp = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            continue
        if lo <= cp <= hi:
            has_target_indic = True
            continue
        if ch in extra_letters:
            continue
        has_other_non_target = True

    ascii_tokens = re.findall(r"[A-Za-z]+", extracted_answer)
    unprompted = [
        tok
        for tok in ascii_tokens
        if tok.casefold() not in ascii_allow and tok not in ROMAN_NUMERALS_UPPER
    ]

    if has_other_non_target:
        cat = "non_target_script_or_ufffd"
        sub = "ufffd" if has_ufffd else "extrinsic_script"
        compliant = False
    elif not unprompted:
        cat = "target_language_compliant"
        compliant = True
        if has_target_indic and not ascii_tokens:
            sub = "target_indic_pure"
        elif has_target_indic:
            sub = "target_indic_plus_allowed_ascii"
        else:
            sub = "numeric_or_allowed_symbol_only"
    elif has_target_indic:
        cat = "mixed_target_with_unprompted_ascii"
        sub = "mixed_script_unprompted"
        compliant = False
    else:
        cat = "ascii_english_drift"
        sub = "pure_ascii_unprompted"
        compliant = False

    return {
        "compliance_category": cat,
        "compliance_subtype": sub,
        "is_language_compliant": compliant,
        "has_target_indic": has_target_indic,
        "has_other_non_target_script": has_other_non_target,
        "ascii_alpha_token_count": len(ascii_tokens),
        "unprompted_ascii_token_count": len(unprompted),
        "unprompted_ascii_tokens": unprompted,
    }
