import json
import hashlib
import unicodedata
from pathlib import Path

LANGUAGES = [
    "bn", "gu", "hi", "kn", "ml",
    "mr", "or", "pa", "ta", "te"
]

DEV = Path("data/raw/xquad_in")
TEST = Path("data/raw/xquad_in_test")

def load(path, lang):
    return json.loads(
        (path / f"xquad_{lang}_{'dev' if path == DEV else 'test'}.json")
        .read_text(encoding="utf-8")
    )["examples"]

def fingerprint(text):
    normalized = unicodedata.normalize(
        "NFC", " ".join(text.split())
    )
    return hashlib.sha256(normalized.encode()).hexdigest()

total_overlaps = 0

print("=== DEVELOPMENT / TEST LEAKAGE AUDIT ===")

for lang in LANGUAGES:
    dev = load(DEV, lang)
    test = load(TEST, lang)

    dev_hashes = {fingerprint(x["context"]) for x in dev}
    test_hashes = {fingerprint(x["context"]) for x in test}

    overlap = dev_hashes & test_hashes
    total_overlaps += len(overlap)

    print(
        f"{lang}: "
        f"dev passages={len(dev_hashes)}, "
        f"test passages={len(test_hashes)}, "
        f"overlap={len(overlap)}"
    )

print("\nTotal language-specific overlaps:", total_overlaps)

if total_overlaps == 0:
    print("PASS: no exact normalized passage overlap detected.")
else:
    print("WARNING: investigate overlapping passages before evaluation.")
