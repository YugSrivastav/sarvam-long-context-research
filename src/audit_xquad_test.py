import json
import time
import pandas as pd

from pathlib import Path
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO = "google/IndicGenBench_xquad_in"

LANGUAGES = [
    "bn", "gu", "hi", "kn", "ml",
    "mr", "or", "pa", "ta", "te"
]

OUT = Path("data/raw/xquad_in_test")
OUT.mkdir(parents=True, exist_ok=True)

tokenizer_path = hf_hub_download(
    repo_id="sarvamai/sarvam-1",
    filename="tokenizer.json",
    local_files_only=True
)

tokenizer = Tokenizer.from_file(tokenizer_path)

results = []

for lang in LANGUAGES:
    filename = f"xquad_{lang}_test.json"

    print(f"\nDownloading {filename}", flush=True)

    for attempt in range(5):
        try:
            path = hf_hub_download(
                repo_id=REPO,
                repo_type="dataset",
                filename=filename,
                local_dir=OUT
            )
            break
        except Exception:
            if attempt == 4:
                raise
            print("Retrying...")
            time.sleep(5)

    data = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    examples = data["examples"]

    passages = {
        " ".join(x["context"].split())
        for x in examples
    }

    lengths = [
        len(tokenizer.encode(
            p, add_special_tokens=False
        ).ids)
        for p in passages
    ]

    results.append({
        "language": lang,
        "qa_examples": len(examples),
        "unique_passages": len(passages),
        "average_passage_tokens": round(
            sum(lengths) / len(lengths), 2
        ),
        "maximum_passage_tokens": max(lengths),
    })

    print(results[-1])

df = pd.DataFrame(results)
df.to_csv("metadata/xquad_test_inventory.csv", index=False)

print("\n=== OFFICIAL TEST SPLIT INVENTORY ===")
print(df.to_string(index=False))
print("\nSaved: metadata/xquad_test_inventory.csv")
