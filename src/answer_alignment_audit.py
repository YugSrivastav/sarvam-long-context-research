import json
import unicodedata
import pandas as pd
from pathlib import Path

ROOT = Path("data/raw/xquad_in")

LANGUAGES = {
    "bn": "Bengali", "gu": "Gujarati",
    "hi": "Hindi", "kn": "Kannada",
    "ml": "Malayalam", "mr": "Marathi",
    "or": "Odia", "pa": "Punjabi",
    "ta": "Tamil", "te": "Telugu"
}

def compact(text):
    text = unicodedata.normalize("NFC", str(text))
    return "".join(
        c for c in text
        if not c.isspace() and c not in "\u200b\ufeff\u00ad"
    )

results = []

for code, language in LANGUAGES.items():
    path = ROOT / f"xquad_{code}_dev.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    stats = {
        "language": language,
        "examples": len(data["examples"]),
        "answer_start_missing": 0,
        "raw_match": 0,
        "whitespace_normalized_match": 0,
        "unmatched": 0
    }

    for example in data["examples"]:
        context = example["context"]
        answers = example["answers"]

        texts = (
            answers.get("text", [])
            if isinstance(answers, dict)
            else [a.get("text", "") for a in answers]
        )

        starts = (
            answers.get("answer_start", [])
            if isinstance(answers, dict)
            else [a.get("answer_start", -1) for a in answers]
        )

        if isinstance(texts, str):
            texts = [texts]

        if not starts or all(x == -1 for x in starts):
            stats["answer_start_missing"] += 1

        raw_ok = any(str(a) in context for a in texts if a)

        normalized_ok = any(
            compact(a) in compact(context)
            for a in texts if a and compact(a)
        )

        stats["raw_match"] += int(raw_ok)
        stats["whitespace_normalized_match"] += int(normalized_ok)
        stats["unmatched"] += int(not normalized_ok)

    results.append(stats)

df = pd.DataFrame(results)
df.to_csv("metadata/answer_alignment_audit.csv", index=False)

print("\n=== ANSWER ALIGNMENT AUDIT ===")
print(df.to_string(index=False))
print("\nTotals:")
print(df.select_dtypes("number").sum().to_string())
print("\nSaved: metadata/answer_alignment_audit.csv")
