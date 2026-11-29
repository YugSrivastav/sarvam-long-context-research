import pandas as pd
import unicodedata
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

FILES = {
    "Bengali": ("data/raw/indicnews_valid/Bengali/LDC/Bengali_LDC_Valid.csv", (0x0980, 0x09FF)),
    "Hindi": ("data/raw/indicnews_valid/Hindi/LDC/Hindi_LDC_Valid.csv", (0x0900, 0x097F)),
    "Tamil": ("data/raw/indicnews_valid/Tamil/LDC/Tamil_LDC_Valid.csv", (0x0B80, 0x0BFF)),
}

tokenizer_path = hf_hub_download(
    repo_id="sarvamai/sarvam-1",
    filename="tokenizer.json",
    local_files_only=True
)

tokenizer = Tokenizer.from_file(tokenizer_path)

results = []

for language, (filename, script_range) in FILES.items():
    print(f"\nAuditing {language}...", flush=True)

    df = pd.read_csv(filename, dtype=str, keep_default_na=False)

    if not {"text", "labels"}.issubset(df.columns):
        raise ValueError(f"Unexpected columns in {filename}")

    df["text"] = df["text"].map(
        lambda x: unicodedata.normalize("NFC", x).strip()
    )

    valid = df[df["text"].str.len() > 0].copy()

    normalized = valid["text"].map(
        lambda x: " ".join(x.split())
    )

    token_counts = [
        len(tokenizer.encode(x, add_special_tokens=False).ids)
        for x in valid["text"]
    ]

    script_ratios = []

    start, end = script_range

    for text in valid["text"]:
        letters = [c for c in text if c.isalpha()]
        ratio = (
            sum(start <= ord(c) <= end for c in letters) / len(letters)
            if letters else 0
        )
        script_ratios.append(ratio)

    label_counts = Counter(
        df.loc[df["text"].str.len() > 0, "labels"]
        .replace("", pd.NA)
        .dropna()
    )

    summary = {
        "language": language,
        "total_rows": len(df),
        "valid_text_rows": len(valid),
        "missing_text": len(df) - len(valid),
        "missing_labels": int((df["labels"].str.strip() == "").sum()),
        "duplicate_articles": int(normalized.duplicated().sum()),
        "unique_articles": int(normalized.nunique()),
        "avg_chars": round(valid["text"].str.len().mean(), 1),
        "avg_tokens": round(sum(token_counts) / len(token_counts), 1),
        "median_tokens": round(pd.Series(token_counts).median(), 1),
        "p90_tokens": int(pd.Series(token_counts).quantile(.90)),
        "max_tokens": max(token_counts),
        "avg_target_script_ratio": round(
            sum(script_ratios) / len(script_ratios), 4
        ),
        "unique_labels": len(label_counts),
        "top_labels": str(label_counts.most_common(10)),
    }

    results.append(summary)
    print(pd.Series(summary).to_string())

out = pd.DataFrame(results)

Path("metadata").mkdir(exist_ok=True)
out.to_csv("metadata/indicnews_quality_audit.csv", index=False)

print("\n=== FINAL AUDIT ===")
print(out.to_string(index=False))
print("\nSaved: metadata/indicnews_quality_audit.csv")
