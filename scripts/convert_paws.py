import pandas as pd
from pathlib import Path

data_dir = Path("data/paws")

splits = {
    "train": "train",
    "validation": "dev",
    "test": "test"
}

for source, target in splits.items():
    df = pd.read_parquet(data_dir / f"{source}.parquet")

    df[["id", "sentence1", "sentence2", "label"]].to_csv(
        data_dir / f"{target}.tsv",
        sep="\t",
        index=False
    )

    print(f"{target}.tsv: {len(df)} pairs")

print("PAWS conversion complete!")