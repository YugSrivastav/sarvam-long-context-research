"""Frozen deterministic normalization and SQuAD-style EM / whitespace-token F1 scoring."""

import unicodedata
from collections import Counter


def normalize_answer(text: str | None) -> str:
    """Normalize text via NFC, casefold, Unicode P* punctuation removal, and whitespace collapse.

    Preserves all Indic letters (L*), combining marks/matras/halant/anusvara (M*), and digits (N*).
    """
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text)).casefold()
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
    return " ".join(s.split())


def compute_em_f1(prediction: str | None, reference: str | None) -> dict:
    """Compute normalized EM and whitespace-token F1 (with empty predictions scoring 0)."""
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(reference)
    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()

    if not norm_pred or not norm_gold:
        em = 0.0
        f1 = 0.0
    else:
        em = 1.0 if norm_pred == norm_gold else 0.0
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            f1 = 0.0
        else:
            prec = num_same / len(pred_tokens)
            rec = num_same / len(gold_tokens)
            f1 = (2.0 * prec * rec) / (prec + rec)

    return {
        "norm_pred": norm_pred,
        "norm_gold": norm_gold,
        "em": em,
        "token_f1": f1,
        "pred_char_len": len(norm_pred),
        "pred_word_len": len(pred_tokens),
        "gold_word_len": len(gold_tokens),
    }
