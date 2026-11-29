import json
import hashlib
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("data/raw/xquad_in_test")

LANGUAGES = [
    "bn", "gu", "hi", "kn", "ml",
    "mr", "or", "pa", "ta", "te"
]

all_ids = {}
all_passage_groups = {}
reports = []

for lang in LANGUAGES:
    path = ROOT / f"xquad_{lang}_test.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )["examples"]

    ids = []
    passages = defaultdict(list)

    for item in data:
        qid = str(item["id"])
        ids.append(qid)

        text = " ".join(item["context"].split())
        digest = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        passages[digest].append(qid)

    id_counts = Counter(ids)

    groups = {
        frozenset(qids)
        for qids in passages.values()
    }

    all_ids[lang] = set(ids)
    all_passage_groups[lang] = groups

    reports.append({
        "language": lang,
        "examples": len(data),
        "unique_question_ids": len(set(ids)),
        "duplicate_question_ids": sum(
            n > 1 for n in id_counts.values()
        ),
        "unique_passages": len(groups),
        "passage_question_min": min(
            map(len, groups)
        ),
        "passage_question_max": max(
            map(len, groups)
        )
    })

common_ids = set.intersection(*all_ids.values())
common_groups = set.intersection(
    *all_passage_groups.values()
)

print("=== TEST ALIGNMENT ===")
print(pd.DataFrame(reports).to_string(index=False))

print("\nQuestion IDs shared across all languages:",
      len(common_ids))

print("Passage groups shared across all languages:",
      len(common_groups))

pd.DataFrame(reports).to_csv(
    "metadata/test_alignment_audit.csv",
    index=False
)

print("\nSaved metadata/test_alignment_audit.csv")
