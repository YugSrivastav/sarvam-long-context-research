import json
import hashlib
import unicodedata
import pandas as pd

from pathlib import Path
from collections import defaultdict
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

FILES = {
    "bn": ("Bengali", "data/raw/indicnews_valid/Bengali/LDC/Bengali_LDC_Valid.csv", (0x0980, 0x09FF)),
    "hi": ("Hindi", "data/raw/indicnews_valid/Hindi/LDC/Hindi_LDC_Valid.csv", (0x0900, 0x097F)),
    "ta": ("Tamil", "data/raw/indicnews_valid/Tamil/LDC/Tamil_LDC_Valid.csv", (0x0B80, 0x0BFF)),
}

tokenizer_path = hf_hub_download(
    "sarvamai/sarvam-1",
    filename="tokenizer.json",
    local_files_only=True
)

tokenizer = Tokenizer.from_file(tokenizer_path)

OUTPUT = Path("data/clean/indicnews")
OUTPUT.mkdir(parents=True, exist_ok=True)

reports = []

for code, (language, filename, script_range) in FILES.items():
    print(f"\nCleaning {language}...", flush=True)

    df = pd.read_csv(filename, dtype=str, keep_default_na=False)

    groups = defaultdict(lambda: {
        "text": "",
        "labels": set(),
        "source_rows": [],
    })

    empty_text = 0
    empty_labels = 0

    for row_number, row in df.iterrows():
        raw = row["text"]

        text = unicodedata.normalize(
            "NFC", " ".join(str(raw).split())
        )

        label = str(row["labels"]).strip()

        if not text:
            empty_text += 1
            continue

        if not label:
            empty_labels += 1

        digest = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        group = groups[digest]
        group["text"] = text
        group["source_rows"].append(int(row_number))

        if label:
            group["labels"].add(label)

    output_file = OUTPUT / f"{code}.jsonl"

    token_counts = []
    script_ratios = []
    label_conflicts = 0

    with output_file.open("w", encoding="utf-8") as f:
        for digest, item in sorted(groups.items()):
            text = item["text"]
            labels = sorted(item["labels"])

            letters = [c for c in text if c.isalpha()]
            start, end = script_range

            script_ratio = (
                sum(start <= ord(c) <= end for c in letters)
                / len(letters)
                if letters else 0
            )

            tokens = len(tokenizer.encode(
                text, add_special_tokens=False
            ).ids)

            token_counts.append(tokens)
            script_ratios.append(script_ratio)

            if len(labels) > 1:
                label_conflicts += 1

            record = {
                "doc_id": digest[:16],
                "language": language,
                "language_code": code,
                "text": text,
                "labels": labels,
                "token_count": tokens,
                "character_count": len(text),
                "target_script_ratio": round(script_ratio, 4),
                "source_rows": item["source_rows"],
            }

            f.write(json.dumps(
                record, ensure_ascii=False
            ) + "\n")

    report = {
        "language": language,
        "source_rows": len(df),
        "empty_text_rows": empty_text,
        "empty_label_rows": empty_labels,
        "unique_documents": len(groups),
        "duplicates_removed": len(df) - empty_text - len(groups),
        "label_conflict_documents": label_conflicts,
        "average_tokens": round(
            sum(token_counts) / len(token_counts), 2
        ),
        "median_tokens": round(
            pd.Series(token_counts).median(), 2
        ),
        "p90_tokens": int(
            pd.Series(token_counts).quantile(0.90)
        ),
        "max_tokens": max(token_counts),
        "average_script_ratio": round(
            sum(script_ratios) / len(script_ratios), 4
        ),
        "output": str(output_file),
    }

    reports.append(report)
    print(pd.Series(report).to_string())

pd.DataFrame(reports).to_csv(
    "metadata/indicnews_cleaning_report.csv",
    index=False
)

print("\n=== CLEANING COMPLETE ===")
print("Saved cleaned articles:", OUTPUT)
print("Saved report: metadata/indicnews_cleaning_report.csv")
