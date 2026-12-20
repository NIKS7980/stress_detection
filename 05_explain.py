import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from lime.lime_text import LimeTextExplainer
from scipy.stats import spearmanr

import config
from common import (agreement_groups, classical_scorer, distilbert_scorer, read_selection, save_fig,
                    test_predictions)

device = "cuda" if torch.cuda.is_available() else "cpu"
level, best = read_selection()
print("device:", device, "| best classical:", best, "| level:", level)

df = pd.read_csv(config.PROCESSED).drop(columns="split").merge(pd.read_csv(config.SPLITS), on="id")
test = df[df.split == "test"].set_index("id")
groups = agreement_groups(test_predictions(best), test_predictions("distilbert_seed42"))

per_group = 1 if config.SMOKE_TEST else config.EXPLAIN_PER_GROUP
sample = pd.concat(g.sample(min(len(g), per_group), random_state=config.SEED)
                   for _, g in groups.reset_index().groupby("group"))
config.RESULTS.mkdir(exist_ok=True)
sample.to_csv(config.RESULTS / "explain_sample.csv", index=False)
print(sample.group.value_counts().to_dict())
# explain text_min: the raw <url> placeholder would otherwise be split into "url" by the masker
texts = test.loc[sample.id, "text_min"].tolist()

pipe = joblib.load(config.MODELS / f"{best}.joblib")
MODELS = {best: classical_scorer(best, level), "distilbert": distilbert_scorer(device)}
# a single space as mask token: masked words are deleted (shap rejects "" as a mask token)
masker = shap.maskers.Text(r"\W+", mask_token=" ")
lime = LimeTextExplainer(class_names=["not stress", "stress"], random_state=config.SEED)
attr = {}
for name, f in MODELS.items():
    sv = shap.Explainer(f, masker, output_names=["not stress", "stress"])(
        texts, max_evals=config.SHAP_MAX_EVALS, batch_size=50)
    rows = [{"id": i, "word": re.sub(r"\W", "", tok).lower(), "position": pos, "value": val}
            for i, s in zip(sample.id, sv) for pos, (tok, val) in enumerate(zip(s.data, s.values[:, 1]))]
    shap_df = pd.DataFrame(rows)
    shap_df = shap_df[shap_df.word != ""]
    shap_df.to_csv(config.RESULTS / f"shap_{name}.csv", index=False)

    rows = []
    for i, t in zip(sample.id, texts):
        exp = lime.explain_instance(t, f, labels=(1,), num_features=config.LIME_FEATURES,
                                    num_samples=config.LIME_SAMPLES)
        rows += [{"id": i, "word": w.lower(), "value": v} for w, v in exp.as_list(label=1)]
    lime_df = pd.DataFrame(rows)
    lime_df.to_csv(config.RESULTS / f"lime_{name}.csv", index=False)
    # per item and word: SHAP sums over positions, LIME already works on the bag of words
    attr[name, "shap"] = shap_df.groupby(["id", "word"])["value"].sum()
    attr[name, "lime"] = lime_df.groupby(["id", "word"])["value"].sum()
    print("explained", name)

n_items = attr[best, "shap"].reset_index().groupby("word")["id"].nunique()
frequent = n_items[n_items >= 5].index
glob = []
for (name, method), a in attr.items():
    a = a.reset_index()
    g = a[a.word.isin(frequent)].groupby("word")["value"]
    top = pd.DataFrame({"mean_abs": g.apply(lambda v: v.abs().mean()), "mean_signed": g.mean()})
    top = top.sort_values("mean_abs", ascending=False).head(20).reset_index()
    glob.append(top.assign(model=name, method=method, rank=range(1, len(top) + 1)))
glob = pd.concat(glob)
glob.to_csv(config.RESULTS / "global_importance.csv", index=False)

rng = np.random.default_rng(config.SEED)
evaluation = []
for name, f in MODELS.items():
    full = f(texts)
    pred = full.argmax(axis=1)
    overlap = [len(set(attr[name, "shap"][i].abs().nlargest(10).index)
                   & set(attr[name, "lime"][i].abs().nlargest(10).index)) / 10 for i in sample.id]
    evaluation.append({"model": name, "measure": "shap_lime_top10_overlap", "value": np.mean(overlap)})

    # Mean drop in the predicted class's score after deleting the given words from each item.
    def deletion_drop(words_per_item):
        cut = [re.sub(r"\b(" + "|".join(map(re.escape, w)) + r")\b", " ", t, flags=re.I) if w else t
               for t, w in zip(texts, words_per_item)]
        after = f(cut)
        return np.mean(full[np.arange(len(texts)), pred] - after[np.arange(len(texts)), pred])

    for method in ["shap", "lime"]:
        # attribution toward the predicted class: stress-class value, sign flipped if "not stress"
        top5 = [(attr[name, method][i] * (1 if p == 1 else -1)).nlargest(5).index.tolist()
                for i, p in zip(sample.id, pred)]
        evaluation.append({"model": name, "measure": f"deletion_top5_{method}", "value": deletion_drop(top5)})
    words = [attr[name, "shap"][i].index.tolist() for i in sample.id]
    random5 = [list(rng.choice(w, size=min(5, len(w)), replace=False)) for w in words]
    evaluation.append({"model": name, "measure": "deletion_random5", "value": deletion_drop(random5)})

coef = pd.Series(pipe.named_steps["clf"].coef_[0], index=pipe.named_steps["tfidf"].get_feature_names_out())
shap_mean = attr[best, "shap"].groupby("word").mean()
common_words = shap_mean.index.intersection(coef.index)
rho = spearmanr(shap_mean[common_words], coef[common_words]).statistic
evaluation.append({"model": best, "measure": "spearman_shap_vs_coef", "value": rho})
evaluation = pd.DataFrame(evaluation)
evaluation.to_csv(config.RESULTS / "explanation_eval.csv", index=False)
print(evaluation.round(4).to_string(index=False))

genre = []
for (name, method), a in attr.items():
    a = a.reset_index()
    for w in config.GENRE_WORDS:
        in_top = ((glob.model == name) & (glob.method == method) & (glob.word == w)).any()
        genre.append({"model": name, "method": method, "word": w, "in_top20": in_top,
                      "n_items": (a.word == w).sum(), "mean_signed": a.loc[a.word == w, "value"].mean()})
genre = pd.DataFrame(genre)
genre.to_csv(config.RESULTS / "genre_attribution.csv", index=False)
print(genre.groupby(["model", "method"])["in_top20"].sum().to_string())

colours = [config.COLOUR_NOT_STRESS, config.COLOUR_STRESS]
titles = {best: f"{config.DISPLAY[best]} (best classical)", "distilbert": "DistilBERT (seed 42)"}
fig, axes = plt.subplots(1, 2, figsize=(config.FIG_WIDTH, 4.8))
for ax, name in zip(axes, MODELS):
    top = glob[(glob.model == name) & (glob.method == "shap")].iloc[::-1]
    ax.barh(top.word, top.mean_abs, color=[colours[int(s > 0)] for s in top.mean_signed])
    ax.set_title(titles[name])
    ax.set_xlabel("Mean |SHAP value|")
save_fig(fig, "shap_global_top20")

fig, axes = plt.subplots(1, 2, figsize=(config.FIG_WIDTH, 3.2))
for ax, name in zip(axes, MODELS):
    both = pd.concat([attr[name, "shap"], attr[name, "lime"]], axis=1, keys=["shap", "lime"]).dropna()
    ax.scatter(both.shap, both.lime, s=8, alpha=0.5, color=config.COLOUR_NOT_STRESS)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_title(titles[name])
    ax.set_xlabel("SHAP value (stress)")
    ax.set_ylabel("LIME weight (stress)")
save_fig(fig, "shap_vs_lime")

fig, ax = plt.subplots(figsize=(config.FIG_WIDTH, 3.6))
labels = ["top 5 (SHAP)", "top 5 (LIME)", "random 5"]
measures = ["deletion_top5_shap", "deletion_top5_lime", "deletion_random5"]
for k, name in enumerate(MODELS):
    values = [evaluation.loc[(evaluation.model == name) & (evaluation.measure == m), "value"].item()
              for m in measures]
    ax.bar(np.arange(3) + (k - 0.5) * 0.4, values, 0.4, label=titles[name], color=["#999999", "#555555"][k])
ax.set_xticks(np.arange(3), labels)
ax.set_ylabel("Mean drop in predicted-class score")
ax.legend(loc="upper right")
save_fig(fig, "deletion_test")
print("saved results and figures")
