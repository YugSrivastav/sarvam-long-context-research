import json
import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO = "google/IndicGenBench_xquad_in"

LANGUAGES = {
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "or": "Odia",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
}

OUT = Path("data/raw/xquad_in")
OUT.mkdir(parents=True, exist_ok=True)

results = []

for code, language in LANGUAGES.items():
    filename = f"xquad_{code}_dev.json"

    print(f"Downloading {language}...", flush=True)

    path = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=filename,
        local_dir=OUT,
    )

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    examples = data["examples"]

    context_lengths = [
        len(x["context"]) for x in examples
    ]

    results.append({
        "language": language,
        "code": code,
        "examples": len(examples),
        "avg_context_chars": round(
            sum(context_lengths) / len(context_lengths), 1
        ),
        "max_context_chars": max(context_lengths),
        "fields": ",".join(examples[0].keys()),
    })

    print(f"  {len(examples)} examples")

df = pd.DataFrame(results)
df.to_csv("metadata/xquad_inventory.csv", index=False)

print("\n=== DATASET INVENTORY ===")
print(df.to_string(index=False))
print("\nSaved: metadata/xquad_inventory.csv")
