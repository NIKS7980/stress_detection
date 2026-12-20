import importlib.metadata
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

import config
from common import PLACEHOLDER, save_fig, text_clean, text_min

df = pd.read_csv(config.RAW)
assert len(df) == 3553
assert df["split"].value_counts().to_dict() == {"train": 2838, "test": 715}
assert not set(df.loc[df.split == "train", "id"]) & set(df.loc[df.split == "test", "id"])

df = df.rename(columns={"text": "text_raw"})
df["text_min"] = df["text_raw"].apply(text_min)
df["text_clean"] = df["text_raw"].apply(text_clean)
df["has_url"] = df["text_raw"].str.contains(PLACEHOLDER)
df["n_words"] = df["text_raw"].str.split().str.len()
tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
df["n_tokens"] = [len(ids) for ids in tokenizer(df["text_min"].tolist())["input_ids"]]
print("posts with <url>:", df["has_url"].sum(), "| empty after cleaning:", (df["text_clean"] == "").sum())

# validation set carved from the distributed training split, stratified by label
train_ids, val_ids = train_test_split(df.loc[df.split == "train", "id"], test_size=config.VAL_SIZE,
                                      stratify=df.loc[df.split == "train", "label"],
                                      random_state=config.SEED)
df.loc[df["id"].isin(val_ids), "split"] = "val"
print(df["split"].value_counts().to_dict())

config.SPLITS.parent.mkdir(parents=True, exist_ok=True)
df[["id", "split"]].to_csv(config.SPLITS, index=False)
df[["id", "subreddit", "split", "label", "text_raw", "text_min", "text_clean",
    "has_url", "n_words", "n_tokens"]].to_csv(config.PROCESSED, index=False)

orig_train = df[df.split != "test"]
rows = [
    ("total posts", len(df)),
    ("stress posts", int(df.label.sum())),
    ("stress %", round(100 * df.label.mean(), 1)),
    ("subreddits", df.subreddit.nunique()),
    ("distributed train posts", len(orig_train)),
    ("distributed train stress %", round(100 * orig_train.label.mean(), 1)),
]
for split in ["train", "val", "test"]:
    part = df[df.split == split]
    rows += [(f"{split} posts", len(part)), (f"{split} stress %", round(100 * part.label.mean(), 1))]
rows += [
    ("median words", int(df.n_words.median())),
    ("max words", int(df.n_words.max())),
    ("median tokens", int(df.n_tokens.median())),
    ("max tokens", int(df.n_tokens.max())),
    ("posts over 512 tokens", int((df.n_tokens > config.MAX_LEN).sum())),
    ("posts with <url>", int(df.has_url.sum())),
]
summary = pd.DataFrame(rows, columns=["statistic", "value"], dtype=object)
config.RESULTS.mkdir(exist_ok=True)
summary.to_csv(config.RESULTS / "dataset_summary.csv", index=False)
print(summary.to_string(index=False))

# leakage audit: exact duplicates after lowercasing and whitespace normalisation
df["norm"] = df["text_raw"].str.lower().str.split().str.join(" ")
dups = df[df.duplicated("norm", keep=False)].copy()
dups["group"] = dups.groupby("norm").ngroup()
dups["conflicting"] = dups.groupby("group")["label"].transform("nunique") > 1
dups = dups.sort_values(["group", "split"])
dups[["group", "id", "split", "label", "conflicting"]].to_csv(config.RESULTS / "leakage_audit.csv", index=False)

train_texts = set(df.loc[df.split != "test", "norm"])
leaked = df[(df.split == "test") & df["norm"].isin(train_texts)]
leaked[["id"]].to_csv(config.RESULTS / "leaked_test_ids.csv", index=False)
print("duplicate groups:", dups.group.nunique(), "| rows:", len(dups),
      "| conflicting groups:", dups.loc[dups.conflicting, "group"].nunique(),
      "| test items duplicated in train:", len(leaked))
for _, row in leaked.iterrows():
    train_labels = df.loc[(df.split != "test") & (df.norm == row.norm), "label"].tolist()
    print(f"  test id {row.id}: label {row.label}, training copies {train_labels}")

packages = ["pandas", "numpy", "scipy", "scikit-learn", "nltk", "matplotlib",
            "torch", "transformers", "shap", "lime", "datasets"]
# platform.processor() is empty on Linux, so read the CPU name from /proc (Linux, incl. Colab)
cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
env = [("python", platform.python_version()), ("os", platform.platform()),
       ("cpu", cpu)]
env += [(p, importlib.metadata.version(p)) for p in packages]
pd.DataFrame(env, columns=["item", "version"]).to_csv(config.RESULTS / "environment.csv", index=False)

colours = [config.COLOUR_NOT_STRESS, config.COLOUR_STRESS]
names = ["not stress", "stress"]

groups = {"overall": df, "train": df[df.split == "train"], "val": df[df.split == "val"],
          "test": df[df.split == "test"]}
fig, ax = plt.subplots(figsize=(config.FIG_WIDTH, 3.6))
x = np.arange(len(groups))
for label in [0, 1]:
    counts = [(part.label == label).sum() for part in groups.values()]
    bars = ax.bar(x + (label - 0.5) * 0.4, counts, 0.4, color=colours[label], label=names[label])
    ax.bar_label(bars, fontsize=8)
ax.set_xticks(x, list(groups))
ax.set_ylabel("Segments")
ax.legend()
save_fig(fig, "class_balance")

by_sub = df.groupby(["subreddit", "label"]).size().unstack()
by_sub = by_sub.loc[by_sub.sum(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(config.FIG_WIDTH, 4))
ax.barh(by_sub.index, by_sub[0], color=colours[0], label=names[0])
ax.barh(by_sub.index, by_sub[1], left=by_sub[0], color=colours[1], label=names[1])
ax.set_xlabel("Segments")
ax.legend()
save_fig(fig, "subreddit_counts")

fig, ax = plt.subplots(figsize=(config.FIG_WIDTH, 3.6))
ax.hist(df.n_tokens, bins=40, color=config.COLOUR_NOT_STRESS, edgecolor="white")
ax.axvline(config.MAX_LEN, color=config.COLOUR_STRESS, linestyle="--", label="512-token limit")
ax.set_xlabel("DistilBERT tokens per segment")
ax.set_ylabel("Segments")
ax.legend()
save_fig(fig, "token_lengths")
print("saved", config.PROCESSED.name, config.SPLITS.name, "and results/ + figures/")
