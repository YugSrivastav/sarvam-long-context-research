import time
import pandas as pd
from huggingface_hub import HfApi

REPO = "ayushbagaria17/indic-nlp"

api = HfApi()

for attempt in range(5):
    try:
        files = list(api.list_repo_tree(
            repo_id=REPO,
            repo_type="dataset",
            recursive=True,
            expand=True
        ))
        break
    except Exception as e:
        print(f"Attempt {attempt + 1} failed: {e}")
        if attempt == 4:
            raise
        time.sleep(5)

rows = []

for item in files:
    path = getattr(item, "path", "")

    if "/LDC/" not in path or not path.endswith(".csv"):
        continue

    size = getattr(item, "size", None)

    rows.append({
        "file": path,
        "size_mb": round(size / 1024**2, 2)
        if size is not None else None
    })

df = pd.DataFrame(rows)

df.to_csv(
    "metadata/indicnews_ldc_inventory.csv",
    index=False
)

print("\n=== LDC FILE INVENTORY ===")
print(df.to_string(index=False))

print("\n=== FILES PER LANGUAGE ===")
df["language"] = df["file"].str.split("/").str[0]
print(df.groupby("language").size())

print("\nTotal LDC files:", len(df))
print("Total size (MB):", round(df["size_mb"].sum(), 2))
