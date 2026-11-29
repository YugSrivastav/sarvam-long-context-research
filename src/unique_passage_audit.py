import json
import pandas as pd
from pathlib import Path
from collections import defaultdict
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

ROOT = Path("data/raw/xquad_in")

tokenizer_path = hf_hub_download(
    "sarvamai/sarvam-1",
    filename="tokenizer.json",
    local_files_only=True
)
tok = Tokenizer.from_file(tokenizer_path)

languages = {
    "bn": "Bengali", "gu": "Gujarati",
    "hi": "Hindi", "kn": "Kannada",
    "ml": "Malayalam", "mr": "Marathi",
    "or": "Odia", "pa": "Punjabi",
    "ta": "Tamil", "te": "Telugu"
}

results = []

for code, language in languages.items():
    data = json.loads(
        (ROOT / f"xquad_{code}_dev.json").read_text(
            encoding="utf-8"
        )
    )["examples"]

    passages = defaultdict(list)

    for item in data:
        context = " ".join(item["context"].split())
        passages[context].append(item)

    token_counts = [
        len(tok.encode(p, add_special_tokens=False).ids)
        for p in passages
    ]

    titles = {
        " ".join(item.get("title", "").split())
        for item in data
    }

    results.append({
        "language": language,
        "qa_examples": len(data),
        "unique_passages": len(passages),
        "unique_titles": len(titles),
        "total_unique_passage_tokens": sum(token_counts),
        "average_passage_tokens": round(
            sum(token_counts) / len(token_counts), 2
        ),
        "largest_passage_tokens": max(token_counts),
        "largest_questions_per_passage": max(
            len(items) for items in passages.values()
        )
    })

df = pd.DataFrame(results)
df.to_csv("metadata/unique_passage_audit.csv", index=False)

print(df.to_string(index=False))
print("\nSaved metadata/unique_passage_audit.csv")
