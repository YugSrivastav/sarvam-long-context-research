import pandas as pd
from itertools import combinations

df = pd.read_csv("metadata/token_audit_examples.csv")
df["id"] = df["id"].astype(str)

languages = sorted(df["language"].unique())
id_sets = {
    lang: set(df[df.language == lang]["id"])
    for lang in languages
}

common_ids = set.intersection(*id_sets.values())
all_ids = set.union(*id_sets.values())

print("=== ALIGNMENT AUDIT ===")
print("Languages:", len(languages))
print("Unique IDs:", len(all_ids))
print("IDs present in all 10 languages:", len(common_ids))

for lang in languages:
    print(lang, ":", len(id_sets[lang]), "examples")

print("\n=== TOKEN EFFICIENCY PROXY ===")

df["tokens_per_character"] = (
    df["context_tokens"] / df["context_chars"]
)

print(df.groupby("language")[
    "tokens_per_character"
].agg(["mean", "median"]).round(4))

if common_ids:
    aligned = df[df.id.isin(common_ids)]

    pivot = aligned.pivot(
        index="id",
        columns="language",
        values="context_tokens"
    )

    pivot.to_csv("metadata/aligned_token_comparison.csv")
    print("\nAligned comparison saved.")
else:
    print("\nNo fully shared IDs found.")

print("\nAudit complete.")
