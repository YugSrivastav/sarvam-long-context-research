"""10-Language Script, Language-Uncertainty & Code-Mixing Compliance Scorer (v3).

Non-destructive 10-language extension beyond src/language_compliance_v2.py (bn/hi/ta frozen).

Design principles:
  1. Preserves numbers, proper names, acronyms, Roman numerals, and technical terms
     grounded in the question, evidence passage, gold answer, or standard unit symbols.
  2. Never equates Unicode script detection with language identity:
     - Marathi (`mr`) and Hindi (`hi`) both use Devanagari (U+0900..097F); Unicode script
       detection alone cannot tell them apart. Shared-script spans without clear
       language-diagnostic function words or exclusive characters (`ळ` U+0933) are
       explicitly labeled uncertain (`script_shared_uncertain`) rather than asserted.
  3. Reports uncertain outputs and code-mixed outputs separately from unambiguous
     monolingual compliance and clear non-target errors.
  4. Never automatically marks legitimate source-grounded code-mixing as an error.
"""

import re
import unicodedata

TARGET_SCRIPT_RANGES = {
    "bn": (0x0980, 0x09FF),  # Bengali
    "gu": (0x0A80, 0x0AFF),  # Gujarati
    "hi": (0x0900, 0x097F),  # Devanagari (shared with mr)
    "kn": (0x0C80, 0x0CFF),  # Kannada
    "ml": (0x0D00, 0x0D7F),  # Malayalam
    "mr": (0x0900, 0x097F),  # Devanagari (shared with hi)
    "or": (0x0B00, 0x0B7F),  # Odia
    "pa": (0x0A00, 0x0A7F),  # Gurmukhi
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
}

SCRIPT_NAMES = {
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Devanagari",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Devanagari",
    "or": "Oriya",
    "pa": "Gurmukhi",
    "ta": "Tamil",
    "te": "Telugu",
}

SHARED_SCRIPT_LANGS = {"hi": "Devanagari", "mr": "Devanagari"}

# High-confidence diagnostic closed-class markers for disambiguating Marathi vs Hindi
# when a Devanagari span contains explicit prose (kept strictly descriptive/diagnostic).
_HI_MARKERS = {
    "है", "हैं", "था", "थी", "थे", "में", "और", "के", "की", "को", "नहीं",
    "गया", "गई", "हुआ", "हुई", "द्वारा", "मिला", "दस्तावेज़", "किया", "गए",
}
_MR_MARKERS = {
    "आहे", "आहेत", "होता", "होती", "होते", "मध्ये", "आणि", "च्या", "साठी", "किंवा",
    "नाही", "झाला", "झाली", "झाले", "केले", "केली", "सापडले", "दस्तऐवज", "मधून", "वर",
}

ROMAN_NUMERALS_UPPER = {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"}
SCIENTIFIC_SYMBOLS_CF = {"t", "b", "d", "k", "c", "f", "m", "s", "km", "kg", "cm", "mm", "ph", "hz", "kb", "mb", "gb"}


def build_example_allowlist(question: str, evidence_passage: str, gold_answer: str) -> tuple[set[str], set[str]]:
    """Build case-folded ASCII token allowlist + verbatim non-target technical letters."""
    combined = f"{question} {evidence_passage} {gold_answer}"
    ascii_allow = set(SCIENTIFIC_SYMBOLS_CF)
    for tok in re.findall(r"[A-Za-z]+", combined):
        ascii_allow.add(tok.casefold())

    extra_letters = {
        ch
        for ch in combined
        if unicodedata.category(ch).startswith("L") and not ("A" <= ch <= "Z" or "a" <= ch <= "z")
    }
    return ascii_allow, extra_letters


def _inspect_shared_devanagari(text: str, target_lang: str) -> str:
    """Assess whether Devanagari text carries diagnostic Hindi vs Marathi evidence or is uncertain."""
    tokens = {
        "".join(ch for ch in t if unicodedata.category(ch)[0] in ("L", "M"))
        for t in text.split()
    }
    tokens.discard("")
    has_lha = "\u0933" in text  # ळ is routine in Marathi and absent in standard Hindi prose
    hi_hits = len(tokens & _HI_MARKERS)
    mr_hits = len(tokens & _MR_MARKERS) + (1 if has_lha else 0)

    if hi_hits == 0 and mr_hits == 0:
        return "shared_script_language_uncertain"
    if target_lang == "hi":
        if mr_hits > 0 and hi_hits == 0:
            return "shared_script_likely_other_language"
        if hi_hits > 0 and mr_hits == 0:
            return "shared_script_lexical_match"
        return "shared_script_language_uncertain"
    if target_lang == "mr":
        if hi_hits > 0 and mr_hits == 0:
            return "shared_script_likely_other_language"
        if mr_hits > 0 and hi_hits == 0:
            return "shared_script_lexical_match"
        return "shared_script_language_uncertain"
    return "shared_script_language_uncertain"


def classify_language_compliance_10lang(
    extracted_answer: str | None,
    lang_code: str,
    question: str,
    evidence_passage: str,
    gold_answer: str,
) -> dict:
    """Evaluate script, language-uncertainty, and code-mixing status without conflating script and language."""
    if lang_code not in TARGET_SCRIPT_RANGES:
        raise ValueError(f"Unsupported lang_code: {lang_code}")

    if not extracted_answer or not extracted_answer.strip():
        return {
            "compliance_category": "empty_or_rejected",
            "compliance_subtype": "empty",
            "script_name": SCRIPT_NAMES[lang_code],
            "script_status": "empty",
            "language_identity_status": "empty",
            "code_mix_status": "none",
            "is_language_uncertain": False,
            "is_code_mixed": False,
            "is_legitimate_code_mixed": False,
            "is_acceptable_preserving_code_mix": False,
            "is_pure_target_script_indic": False,
            "is_error": True,
            "has_target_script": False,
            "has_other_non_target_script": False,
            "has_ufffd": False,
            "ascii_alpha_token_count": 0,
            "allowed_ascii_tokens": [],
            "unprompted_ascii_token_count": 0,
            "unprompted_ascii_tokens": [],
        }

    lo, hi = TARGET_SCRIPT_RANGES[lang_code]
    ascii_allow, extra_letters = build_example_allowlist(question, evidence_passage, gold_answer)

    has_ufffd = "\ufffd" in extracted_answer
    has_target_script = False
    has_other_non_target = has_ufffd

    for ch in extracted_answer:
        if not unicodedata.category(ch).startswith("L"):
            continue
        cp = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            continue
        if lo <= cp <= hi:
            has_target_script = True
            continue
        if ch in extra_letters:
            continue
        has_other_non_target = True

    ascii_tokens = re.findall(r"[A-Za-z]+", extracted_answer)
    allowed_ascii = [
        tok for tok in ascii_tokens
        if tok.casefold() in ascii_allow or tok in ROMAN_NUMERALS_UPPER
    ]
    unprompted = [
        tok for tok in ascii_tokens
        if tok.casefold() not in ascii_allow and tok not in ROMAN_NUMERALS_UPPER
    ]

    # Separate code-mixing status
    if has_target_script and ascii_tokens:
        if unprompted:
            code_mix_status = "unprompted_code_mix"
        else:
            code_mix_status = "legitimate_source_code_mix"
    else:
        code_mix_status = "none"

    is_code_mixed = code_mix_status != "none"
    is_legit_code_mixed = code_mix_status == "legitimate_source_code_mix"

    # Script status & language identity uncertainty separation
    if has_other_non_target:
        cat = "non_target_script_or_ufffd"
        sub = "ufffd" if has_ufffd else "extrinsic_script"
        script_status = sub
        lang_id_status = "non_target_script_or_corrupt"
        is_uncertain = False
        is_acceptable = False
        is_pure_indic = False
        is_error = True
    elif unprompted and not has_target_script:
        cat = "ascii_english_drift"
        sub = "pure_ascii_unprompted"
        script_status = "ascii_only_drift"
        lang_id_status = "english_or_ascii_drift"
        is_uncertain = False
        is_acceptable = False
        is_pure_indic = False
        is_error = True
    elif unprompted and has_target_script:
        # Report unprompted code-mixing separately from pure English drift and pure compliant outputs
        cat = "unprompted_code_mixed"
        sub = "target_script_plus_unprompted_ascii"
        script_status = "target_script_with_unprompted_ascii"
        lang_id_status = (
            _inspect_shared_devanagari(extracted_answer, lang_code)
            if lang_code in SHARED_SCRIPT_LANGS
            else "target_script_with_unprompted_ascii"
        )
        is_uncertain = lang_id_status == "shared_script_language_uncertain"
        is_acceptable = False
        is_pure_indic = False
        is_error = True
    elif not has_target_script:
        # Pure digits, symbols, Roman numerals, or passage-grounded ASCII technical terms/names
        cat = "numeric_or_allowed_source_only"
        sub = "pure_digits_or_symbols" if not ascii_tokens else "allowed_source_ascii_entity"
        script_status = "no_indic_letters_allowed_source"
        lang_id_status = "script_neutral_allowed_source_uncertain_lang"
        is_uncertain = True  # Numbers/acronyms are compliant & preserved, though script-neutral
        is_acceptable = True
        is_pure_indic = False
        is_error = False
    else:
        # Target script present and ALL ASCII tokens (if any) are passage/source grounded or Roman/unit symbols
        if lang_code in SHARED_SCRIPT_LANGS:
            lang_id_status = _inspect_shared_devanagari(extracted_answer, lang_code)
            if lang_id_status == "shared_script_likely_other_language":
                cat = "uncertain_shared_script_cross_language"
                sub = f"{lang_code}_expected_opposite_devanagari_markers"
                script_status = "target_script_devanagari"
                is_uncertain = True
                is_acceptable = False
                is_pure_indic = False
                is_error = True
            elif lang_id_status == "shared_script_language_uncertain":
                cat = "uncertain_shared_script"
                sub = "devanagari_non_discriminative_legit_mix" if is_legit_code_mixed else "devanagari_non_discriminative"
                script_status = "target_script_devanagari"
                is_uncertain = True
                # Not classified as an error: short/entity Devanagari answers without function words are valid
                is_acceptable = True
                is_pure_indic = not is_legit_code_mixed
                is_error = False
            else:
                cat = "legitimate_code_mixed" if is_legit_code_mixed else "target_language_compliant"
                sub = "target_indic_plus_allowed_ascii" if is_legit_code_mixed else "target_indic_pure"
                script_status = "target_script_devanagari"
                is_uncertain = False
                is_acceptable = True
                is_pure_indic = not is_legit_code_mixed
                is_error = False
        else:
            # Unique Indic block for bn/gu/kn/ml/or/pa/ta/te
            cat = "legitimate_code_mixed" if is_legit_code_mixed else "target_language_compliant"
            sub = "target_indic_plus_allowed_ascii" if is_legit_code_mixed else "target_indic_pure"
            script_status = f"target_script_{SCRIPT_NAMES[lang_code].lower()}"
            # Single-word proper nouns in target script don't prove syntax, though script matches cleanly
            lang_id_status = "unique_target_script_detected"
            is_uncertain = False
            is_acceptable = True
            is_pure_indic = not is_legit_code_mixed
            is_error = False

    return {
        "compliance_category": cat,
        "compliance_subtype": sub,
        "script_name": SCRIPT_NAMES[lang_code],
        "script_status": script_status,
        "language_identity_status": lang_id_status,
        "code_mix_status": code_mix_status,
        "is_language_uncertain": is_uncertain,
        "is_code_mixed": is_code_mixed,
        "is_legitimate_code_mixed": is_legit_code_mixed,
        "is_acceptable_preserving_code_mix": is_acceptable,
        "is_pure_target_script_indic": is_pure_indic,
        "is_error": is_error,
        "has_target_script": has_target_script,
        "has_other_non_target_script": has_other_non_target,
        "has_ufffd": has_ufffd,
        "ascii_alpha_token_count": len(ascii_tokens),
        "allowed_ascii_tokens": allowed_ascii,
        "unprompted_ascii_token_count": len(unprompted),
        "unprompted_ascii_tokens": unprompted,
    }
