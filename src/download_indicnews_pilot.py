import time
import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO = "ayushbagaria17/indic-nlp"

FILES = [
    "Bengali/LDC/Bengali_LDC_Valid.csv",
    "Hindi/LDC/Hindi_LDC_Valid.csv",
    "Tamil/LDC/Tamil_LDC_Valid.csv",
]

OUT = Path("data/raw/indicnews_valid")
OUT.mkdir(parents=True, exist_ok=True)

for filename in FILES:
    print(f"\nDownloading {filename}")

    for attempt in range(5):
        try:
            path = hf_hub_download(
                repo_id=REPO,
                repo_type="dataset",
                filename=filename,
                local_dir=OUT,
            )
            break
        except Exception as e:
            if attempt == 4:
                raise
            print("Retry:", e)
            time.sleep(5)

    print("Saved:", path)

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print("Sample:")
    print(df.head(1).to_string(index=False)[:1500])

    text_columns = df.select_dtypes(include="object").columns

    for col in text_columns:
        lengths = df[col].dropna().astype(str).str.len()

        print(
            col,
            "nonempty:", len(lengths),
            "average characters:", round(lengths.mean(), 1),
            "maximum characters:", lengths.max()
        )

print("\nPILOT DOWNLOAD AND INSPECTION COMPLETE")
