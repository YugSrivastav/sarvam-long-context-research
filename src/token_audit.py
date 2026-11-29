import json
import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path("data/raw/xquad_in")

LANGUAGES = {
    "bn": "Bengali", "gu": "Gujarati",
    "hi": "Hindi", "kn": "Kannada",
    "ml": "Malayalam", "mr": "Marathi",
    "or": "Odia", "pa": "Punjabi",
    "ta": "Tamil", "te": "Telugu"
}

print("Loading cached Sarvam tokenizer...")

tokenizer_path = hf_hub_download(
    repo_id="sarvamai/sarvam-1",
    filename="tokenizer.json",
    local_files_only=True
)

tokenizer = Tokenizer.from_file(tokenizer_path)

def count_tokens(text):
    return len(tokenizer.encode(
        str(text), add_special_tokens=False
    ).ids)

rows = []

for code, language in LANGUAGES.items():
    path = ROOT / f"xquad_{code}_dev.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    for example in data["examples"]:
        answers = example["answers"]

        if isinstance(answers, dict):
            answer = (answers.get("text") or [""])[0]
        else:
            answer = answers[0]["text"] if answers else ""

        rows.append({
            "language": language,
            "id": example["id"],
            "context_chars": len(example["context"]),
            "context_tokens": count_tokens(example["context"]),
            "question_tokens": count_tokens(example["question"]),
            "answer_tokens": count_tokens(answer)
        })

df = pd.DataFrame(rows)

df.to_csv("metadata/token_audit_examples.csv", index=False)

summary = df.groupby("language").agg(
    examples=("id", "count"),
    avg_context_tokens=("context_tokens", "mean"),
    median_context_tokens=("context_tokens", "median"),
    max_context_tokens=("context_tokens", "max"),
    avg_question_tokens=("question_tokens", "mean"),
    avg_answer_tokens=("answer_tokens", "mean")
).round(2)

summary.to_csv("metadata/token_audit_summary.csv")

print("\n=== SARVAM TOKENIZER AUDIT ===")
print(summary.to_string())
print("\nSaved both CSV files.")
