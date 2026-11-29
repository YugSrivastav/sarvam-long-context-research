import json
import random
import hashlib
import pandas as pd

from pathlib import Path
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

LANGUAGES = {
    "bn": "Bengali",
    "hi": "Hindi",
    "ta": "Tamil",
}

LENGTHS = [4000, 8000, 12000, 16000]
POSITIONS = [10, 50, 90]
SEED = 20261124
EXAMPLES_PER_LANGUAGE = 3

ROOT = Path("data/raw/xquad_in")
OUT = Path("data/generated/pilot")
OUT.mkdir(parents=True, exist_ok=True)

tokenizer_path = hf_hub_download(
    repo_id="sarvamai/sarvam-1",
    filename="tokenizer.json",
    local_files_only=True
)
tok = Tokenizer.from_file(tokenizer_path)


def load_language(code):
    path = ROOT / f"xquad_{code}_dev.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(x["id"]): x for x in data["examples"]}


def get_answers(example):
    answers = example["answers"]

    if isinstance(answers, dict):
        values = answers.get("text", [])
    elif isinstance(answers, list):
        values = [
            x.get("text", "") if isinstance(x, dict) else str(x)
            for x in answers
        ]
    else:
        values = []

    if isinstance(values, str):
        values = [values]

    return [str(x).strip() for x in values if str(x).strip()]


def document(example):
    return (
        f"Document ID: {example['id']}\n"
        f"Title: {example.get('title', '')}\n"
        f"{example['context'].strip()}"
    )


def encode(text):
    return tok.encode(text, add_special_tokens=False).ids


def make_prompt(example, filler_examples, target_tokens, position):
    answers = get_answers(example)

    if not answers:
        raise ValueError(f"No answer found for {example['id']}")

    evidence = document(example)

    if not any(a.casefold() in evidence.casefold() for a in answers):
        raise ValueError(
            f"Answer absent from evidence: {example['id']}"
        )

    # Avoid answer leakage through distractor documents.
    blocked = [a.casefold() for a in answers if len(a) >= 4]

    safe_fillers = [
        document(x)
        for x in filler_examples
        if not any(
            answer in (
                x.get("title", "") + "\n" + x["context"]
            ).casefold()
            for answer in blocked
        )
    ]

    if len(safe_fillers) < 10:
        raise ValueError(
            f"Too few safe distractors for {example['id']}"
        )

    filler_ids = encode("\n\n".join(safe_fillers))
    evidence_ids = encode(evidence)
    separator_ids = encode("\n\n")

    header = (
        "Answer the question using only the following documents. "
        "If the answer is absent, respond Not found.\n\n"
        "Context:\n"
    )
    footer = (
        f"\n\nQuestion: {example['question']}\nAnswer:"
    )

    header_tokens = len(encode(header))
    footer_tokens = len(encode(footer))

    body_budget = (
        target_tokens
        - header_tokens
        - footer_tokens
        - len(evidence_ids)
        - 2 * len(separator_ids)
    )

    if body_budget <= 0:
        raise ValueError("Target context budget too small")

    before = round(body_budget * position / 100)
    after = body_budget - before

    prefix_ids = filler_ids[:before]

    if len(prefix_ids) < before:
        raise ValueError("Insufficient prefix material")

    suffix_length = after

    # Adjust suffix length until the COMPLETE prompt has
    # exactly the requested token count.
    for _ in range(20):
        suffix_ids = filler_ids[
            before:before + suffix_length
        ]

        if len(suffix_ids) < suffix_length:
            raise ValueError("Insufficient filler material")

        context_ids = (
            prefix_ids
            + separator_ids
            + evidence_ids
            + separator_ids
            + suffix_ids
        )

        context_text = tok.decode(context_ids)

        prompt = header + context_text + footer
        actual_tokens = len(encode(prompt))

        difference = target_tokens - actual_tokens

        if difference == 0:
            break

        suffix_length += difference

        if suffix_length < 0:
            raise ValueError("Cannot fit requested token budget")
    else:
        raise ValueError("Could not achieve exact token budget")

    decoded_evidence = tok.decode(evidence_ids)
    evidence_offset = context_text.find(decoded_evidence)

    if evidence_offset < 0:
        raise ValueError("Could not locate evidence in context")

    context_token_count = len(encode(context_text))
    evidence_token_offset = len(
        encode(context_text[:evidence_offset])
    )

    actual_position = (
        100 * evidence_token_offset / context_token_count
    )

    return {
        "prompt": prompt,
        "answers": answers,
        "prompt_tokens": actual_tokens,
        "context_tokens": context_token_count,
        "evidence_position_requested": position,
        "evidence_position_actual": round(actual_position, 2),
        "evidence_source_id": str(example["id"]),
    }


print("Loading all ten language datasets...")

all_data = {
    code: load_language(code)
    for code in [
        "bn", "gu", "hi", "kn", "ml",
        "mr", "or", "pa", "ta", "te"
    ]
}

common_ids = set.intersection(*[
    set(x.keys()) for x in all_data.values()
])

common_ids = sorted(common_ids)

print("Common aligned source IDs:", len(common_ids))

rng = random.Random(SEED)

selected_ids = rng.sample(
    common_ids,
    EXAMPLES_PER_LANGUAGE
)

print("Selected pilot IDs:", selected_ids)

records = []
manifest = []

for code, language in LANGUAGES.items():
    data = all_data[code]

    for source_id in selected_ids:
        example = data[source_id]

        # Same distractor ordering for aligned languages.
        digest = hashlib.sha256(
            f"{SEED}:{source_id}".encode()
        ).hexdigest()

        local_rng = random.Random(int(digest[:8], 16))

        distractor_ids = [
            x for x in common_ids if x != source_id
        ]

        local_rng.shuffle(distractor_ids)

        fillers = [
            data[x] for x in distractor_ids
        ]

        for length in LENGTHS:
            for position in POSITIONS:
                result = make_prompt(
                    example,
                    fillers,
                    length,
                    position
                )

                record = {
                    "language": language,
                    "language_code": code,
                    "source_id": source_id,
                    "target_prompt_tokens": length,
                    "requested_position": position,
                    "question": example["question"],
                    "prompt": result["prompt"],
                    "answers": result["answers"],
                    "actual_prompt_tokens": result["prompt_tokens"],
                    "actual_context_tokens": result["context_tokens"],
                    "actual_evidence_position": (
                        result["evidence_position_actual"]
                    ),
                    "evidence_source_id": (
                        result["evidence_source_id"]
                    ),
                    "seed": SEED,
                }

                records.append(record)

                manifest.append({
                    k: v for k, v in record.items()
                    if k not in ["prompt", "answers"]
                })

                print(
                    language,
                    source_id,
                    length,
                    position,
                    "->",
                    result["prompt_tokens"],
                    "tokens"
                )

with open(OUT / "pilot.jsonl", "w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

pd.DataFrame(manifest).to_csv(
    OUT / "pilot_manifest.csv",
    index=False
)

print("\n=== PILOT GENERATION COMPLETE ===")
print("Total prompts:", len(records))
print("Expected prompts:", 108)
print("Saved:", OUT / "pilot.jsonl")
print("Saved:", OUT / "pilot_manifest.csv")
