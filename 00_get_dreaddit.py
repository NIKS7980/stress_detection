import pandas as pd
from datasets import load_dataset

import config

ds = load_dataset("andreagasparini/dreaddit")

parts = []
for split in ["train", "test"]:
    part = ds[split].to_pandas()
    part["split"] = split
    parts.append(part)
df = pd.concat(parts, ignore_index=True)[["id", "subreddit", "split", "label", "text"]]
print(df["split"].value_counts().to_dict())

ours = pd.read_csv(config.RAW)
print("matches data/raw/dreaddit_ready.csv:", df.equals(ours))
