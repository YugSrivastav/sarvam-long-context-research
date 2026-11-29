import pandas as pd

df = pd.read_csv("metadata/token_audit_examples.csv")
df["id"] = df["id"].astype(str)

languages = sorted(df["language"].unique())

sets = [
    set(df[df.language == lang]["id"])
    for lang in languages
]

common = set.intersection(*sets)
matched = df[df.id.isin(common)]

wide = matched.pivot(
    index="id",
    columns="language",
    values="context_tokens"
)

wide.to_csv("metadata/paired_token_counts.csv")

print("Matched examples:", len(wide))
print("\n=== MEAN TOKENS PER MATCHED EXAMPLE ===")
print(wide.mean().sort_values(ascending=False).round(2))

print("\n=== MEDIAN TOKENS PER MATCHED EXAMPLE ===")
print(wide.median().sort_values(ascending=False).round(2))

print("\nSaved: metadata/paired_token_counts.csv")
