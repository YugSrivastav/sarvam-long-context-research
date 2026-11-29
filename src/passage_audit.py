import json
import unicodedata
from pathlib import Path
from collections import Counter

ROOT = Path("data/raw/xquad_in")

languages = ["bn", "gu", "hi", "kn", "ml",
             "mr", "or", "pa", "ta", "te"]

for lang in languages:
    data = json.loads(
        (ROOT / f"xquad_{lang}_dev.json").read_text(
            encoding="utf-8"
        )
    )["examples"]

    groups = Counter(
        " ".join(
            unicodedata.normalize("NFC", x["context"]).split()
        )
        for x in data
    )

    print(f"\n{lang.upper()}")
    print("QA examples:", len(data))
    print("Unique passages:", len(groups))
    print("Repeated passages:", sum(n > 1 for n in groups.values()))
    print("Largest questions per passage:", max(groups.values()))

print("\nPASSAGE AUDIT COMPLETE")
