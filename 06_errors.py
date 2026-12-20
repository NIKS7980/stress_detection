import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config
from common import (agreement_groups, classical_scorer, distilbert_scorer, read_selection, save_fig,
                    test_predictions)

level, best = read_selection()
df = pd.read_csv(config.PROCESSED).drop(columns="split").merge(pd.read_csv(config.SPLITS), on="id")
test = df[df.split == "test"].set_index("id")
pred = {best: test_predictions(best), "distilbert": test_predictions("distilbert_seed42")}
test = test.loc[pred[best].index]
groups = agreement_groups(pred[best], pred["distilbert"])

partition = groups.value_counts().rename_axis("group").reset_index(name="n")
partition.to_csv(config.RESULTS / "error_partition.csv", index=False)
print(partition.to_string(index=False))
types = pd.DataFrame([{"model": name, "fp": int(((p.y_pred == 1) & (p.y_true == 0)).sum()),
                       "fn": int(((p.y_pred == 0) & (p.y_true == 1)).sum())} for name, p in pred.items()])
types.to_csv(config.RESULTS / "error_types.csv", index=False)
print(types.to_string(index=False))

test["length"] = pd.qcut(test.n_words, 3, labels=["short", "medium", "long"])
for col in ["subreddit", "length"]:
    rows = []
    for name, p in pred.items():
        for value, idx in test.groupby(col, observed=True).groups.items():
            part = p.loc[idx]
            rows.append({col: value, "model": name, "n": len(part),
                         "error_rate": (part.y_pred != part.y_true).mean(),
                         "macro_f1": f1_score(part.y_true, part.y_pred, average="macro")})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS / f"per_{col}.csv", index=False)
    print(table.pivot(index=col, columns="model", values="error_rate").round(3).to_string())

# genre masking: re-predict locally both the original and the masked text, so any flip comes from the masking
scorers = {best: classical_scorer(best, level), "distilbert": distilbert_scorer("cpu")}
genre_re = re.compile(r"\b(?:" + "|".join(config.GENRE_WORDS) + r")\b", re.I)
has_genre = test.text_min.str.contains(genre_re).to_numpy()
masked = [" ".join(genre_re.sub(" ", t).split()) for t in test.text_min]
y = test.label.to_numpy()
rows = []
for name, f in scorers.items():
    before = f(test.text_min.tolist()).argmax(axis=1)
    after = f(masked).argmax(axis=1)
    same = (before == pred[name].y_pred.to_numpy()).sum()
    print(f"{name}: local predictions match the stored ones for {same} of {len(y)} items")
    rows.append({"model": name, "n_items": len(y), "n_with_genre_word": has_genre.sum(),
                 "macro_f1_before": f1_score(y, before, average="macro"),
                 "macro_f1_after": f1_score(y, after, average="macro"),
                 "macro_f1_before_genre_items": f1_score(y[has_genre], before[has_genre], average="macro"),
                 "macro_f1_after_genre_items": f1_score(y[has_genre], after[has_genre], average="macro"),
                 "pct_flipped_all": 100 * (before != after).mean(),
                 "pct_flipped_genre_items": 100 * (before[has_genre] != after[has_genre]).mean()})
genre = pd.DataFrame(rows)
genre.to_csv(config.RESULTS / "genre_masking.csv", index=False)
print(genre.round(4).T.to_string())

words = test.text_min.str.lower().str.replace("'", "").str.findall(r"\w+")
first = {"i", "me", "my", "mine", "myself"}
third = {"he", "him", "his", "himself", "she", "her", "hers", "herself",
         "they", "them", "their", "theirs", "themselves"}
audit = pd.read_csv(config.RESULTS / "leakage_audit.csv")
flags = pd.DataFrame({"has_negation": words.apply(lambda w: bool(set(w) & set(config.NEGATIONS))),
                      "has_url": test.has_url,
                      "duplicate": test.index.isin(audit.id),
                      "conflicting_duplicate": test.index.isin(audit.loc[audit.conflicting, "id"]),
                      "n_words": test.n_words,
                      # add-one so posts without third-person pronouns still get a ratio
                      "first_third_ratio": words.apply(lambda w: (sum(t in first for t in w) + 1)
                                                       / (sum(t in third for t in w) + 1))})
flags.reset_index().to_csv(config.RESULTS / "test_flags.csv", index=False)
by_group = flags.groupby(groups).mean().round(3)
by_group.to_csv(config.RESULTS / "flags_by_group.csv")
print(by_group.to_string())

errors = groups[groups != "both_right"].reset_index()
sheet = pd.concat(g.sample(min(len(g), config.CODE_PER_GROUP), random_state=config.SEED)
                  for _, g in errors.groupby("group")).set_index("id")
sheet = sheet.join(test[["subreddit", "label"]]).rename(columns={"label": "y_true"})
for name, p in pred.items():
    sheet[f"pred_{name}"] = p.loc[sheet.index, "y_pred"]
    sheet[f"score_{name}"] = p.loc[sheet.index, "score"].round(3)
sheet = sheet.join(flags).join(test.text_raw.rename("text")).assign(code="", note="")
sheet.reset_index().to_csv(config.RESULTS / "error_coding_sheet.csv", index=False)
print("coding sheet:", sheet.group.value_counts().to_dict(), "(contains post text: git-ignored)")

coded_path = config.RESULTS / "error_coding_sheet_coded.csv"
if coded_path.exists():
    coded = pd.read_csv(coded_path)
    summary = pd.crosstab(coded.code, coded.group)
    summary.to_csv(config.RESULTS / "error_coding_summary.csv")
    print(summary.to_string())
    fig, ax = plt.subplots(figsize=(config.FIG_WIDTH, 3.4))
    summary.plot.barh(ax=ax, color=["#999999", "#555555", config.COLOUR_STRESS])
    ax.set_xlabel("Items")
    ax.set_ylabel("")
    save_fig(fig, "error_coding")
else:
    print("waiting for coding: save the coded copy as", coded_path.name)

rates = pd.read_csv(config.RESULTS / "per_subreddit.csv").pivot(index="subreddit", columns="model",
                                                                values="error_rate")
rates = rates.sort_values("distilbert")
fig, ax = plt.subplots(figsize=(config.FIG_WIDTH, 4))
y_pos = np.arange(len(rates))
ax.barh(y_pos - 0.2, rates[best], 0.4, color="#999999", label=f"{config.DISPLAY[best]} (best classical)")
ax.barh(y_pos + 0.2, rates["distilbert"], 0.4, color="#555555", label="DistilBERT (seed 42)")
ax.set_yticks(y_pos, rates.index)
ax.set_xlabel("Test error rate")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
save_fig(fig, "per_subreddit_error")
