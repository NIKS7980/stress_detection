import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

import config
from common import read_selection, save_fig

NAMES = {**config.DISPLAY, "distilbert_seed42": "DistilBERT (seed 42)"}
_, best = read_selection()
print("best classical model:", best)

test = {}
for name in ["logreg", "nb", "svm"] + [f"distilbert_seed{s}" for s in config.SEEDS]:
    preds = pd.read_csv(config.RESULTS / "predictions" / f"{name}.csv")
    test[name] = preds[preds.split == "test"].sort_values("id").reset_index(drop=True)
y = test["logreg"].y_true.to_numpy()
assert all((p.id.to_numpy() == test["logreg"].id.to_numpy()).all() for p in test.values())


def metrics(y_true, pred, score):
    return {"accuracy": accuracy_score(y_true, pred),
            "macro_precision": precision_score(y_true, pred, average="macro", zero_division=0),
            "macro_recall": recall_score(y_true, pred, average="macro"),
            "macro_f1": f1_score(y_true, pred, average="macro"),
            "f1_stress": f1_score(y_true, pred),
            "f1_not_stress": f1_score(y_true, pred, pos_label=0),
            "roc_auc": roc_auc_score(y_true, score)}


def mcnemar(y_true, pred_a, pred_b):
    """Continuity-corrected McNemar test on paired predictions."""
    a_right = pred_a == y_true
    b_right = pred_b == y_true
    b = int(np.sum(a_right & ~b_right))
    c = int(np.sum(~a_right & b_right))
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    exact_p = binomtest(b, b + c, 0.5).pvalue
    return b, c, stat, chi2.sf(stat, df=1), exact_p


all_metrics = {name: metrics(y, p.y_pred, p.score) for name, p in test.items()}
seeds = pd.DataFrame([all_metrics[f"distilbert_seed{s}"] for s in config.SEEDS])
# majority class is "stress"; a constant score gives ROC-AUC 0.5
main = {"majority_baseline": metrics(y, np.ones_like(y), np.zeros(len(y)))}
main.update({name: all_metrics[name] for name in ["logreg", "nb", "svm"]})
main["distilbert_mean"] = seeds.mean().to_dict()
main["distilbert_sd"] = seeds.std(ddof=1).to_dict()
main["distilbert_seed42"] = all_metrics["distilbert_seed42"]
main = pd.DataFrame(main).T.rename_axis("model").reset_index()
main.to_csv(config.RESULTS / "main_results.csv", index=False)
print(main.round(4).to_string(index=False))

log = pd.read_csv(config.RESULTS / "transformer_log.csv")
per_seed = log[log.selected][["seed", "epoch", "val_macro_f1"]].rename(columns={"epoch": "selected_epoch"})
per_seed["test_accuracy"] = seeds["accuracy"].to_numpy()
per_seed["test_macro_f1"] = seeds["macro_f1"].to_numpy()
per_seed.to_csv(config.RESULTS / "distilbert_seeds.csv", index=False)
print(per_seed.round(4).to_string(index=False))

confusion = []
for name in NAMES:
    tn, fp, fn, tp = confusion_matrix(y, test[name].y_pred).ravel()
    confusion.append({"model": name, "tn": tn, "fp": fp, "fn": fn, "tp": tp, "errors": fp + fn,
                      "recall_not_stress": tn / (tn + fp), "recall_stress": tp / (tp + fn)})
confusion = pd.DataFrame(confusion)
confusion.to_csv(config.RESULTS / "confusion.csv", index=False)
print(confusion.round(4).to_string(index=False))

# paired bootstrap: the same resampled test indices are used for every model
rng = np.random.default_rng(config.SEED)
idx = rng.integers(0, len(y), size=(config.N_BOOT, len(y)))
boot = {}
for name in NAMES:
    pred = test[name].y_pred.to_numpy()
    boot[name] = {"accuracy": np.array([accuracy_score(y[i], pred[i]) for i in idx]),
                  "macro_f1": np.array([f1_score(y[i], pred[i], average="macro") for i in idx])}
boot["difference"] = {m: boot["distilbert_seed42"][m] - boot[best][m] for m in ["accuracy", "macro_f1"]}
point = {name: all_metrics[name] for name in NAMES}
point["difference"] = {m: point["distilbert_seed42"][m] - point[best][m] for m in ["accuracy", "macro_f1"]}
ci = pd.DataFrame([{"model": name, "metric": m, "value": point[name][m],
                    "ci_low": np.percentile(boot[name][m], 2.5),
                    "ci_high": np.percentile(boot[name][m], 97.5)}
                   for name in boot for m in ["accuracy", "macro_f1"]])
ci.to_csv(config.RESULTS / "bootstrap_ci.csv", index=False)
print(ci.round(4).to_string(index=False))

rows = []
for seed in config.SEEDS:
    pred_c = test[best].y_pred.to_numpy()
    pred_d = test[f"distilbert_seed{seed}"].y_pred.to_numpy()
    only_c, only_d, stat, p, exact_p = mcnemar(y, pred_c, pred_d)
    both_right = int(np.sum((pred_c == y) & (pred_d == y)))
    rows.append({"seed": seed, "primary": seed == 42, "both_right": both_right,
                 "only_classical_right": only_c, "only_distilbert_right": only_d,
                 "both_wrong": len(y) - both_right - only_c - only_d,
                 "chi2": stat, "p": p, "exact_p": exact_p, "significant": p < 0.05})
mcn = pd.DataFrame(rows)
mcn.to_csv(config.RESULTS / "mcnemar.csv", index=False)
print(mcn.round(4).to_string(index=False))
print(f"significant in {mcn.significant.sum()} of {len(mcn)} seeds")

leaked = set(pd.read_csv(config.RESULTS / "leaked_test_ids.csv").id)
keep = ~test["logreg"].id.isin(leaked).to_numpy()
sens = []
for name in NAMES:
    p = test[name]
    for subset, mask in [("all", np.ones(len(y), bool)), ("without_leaked", keep)]:
        sens.append({"model": name, "subset": subset, "n": mask.sum(),
                     **metrics(y[mask], p.y_pred[mask], p.score[mask])})
pd.DataFrame(sens).to_csv(config.RESULTS / "sensitivity.csv", index=False)

eff = pd.read_csv(config.RESULTS / "efficiency.csv")
is_bert = eff.model.str.startswith("distilbert")
bert = eff[is_bert].iloc[[0]].assign(model="distilbert (mean of seeds)",
                                     train_time_s=eff[is_bert].train_time_s.mean(),
                                     test_infer_time_s=eff[is_bert].test_infer_time_s.mean())
pd.concat([eff[~is_bert], bert]).to_csv(config.RESULTS / "efficiency_summary.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(config.FIG_WIDTH, 3), sharey=True)
labels = ["Logistic\nRegression", "Naive\nBayes", "SVM", "DistilBERT\n(5 seeds)"]
for ax, m, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro-F1"]):
    values = [all_metrics[n][m] for n in ["logreg", "nb", "svm"]] + [seeds[m].mean()]
    low = [values[i] - np.percentile(boot[n][m], 2.5) for i, n in enumerate(["logreg", "nb", "svm"])]
    high = [np.percentile(boot[n][m], 97.5) - values[i] for i, n in enumerate(["logreg", "nb", "svm"])]
    errors = [low + [seeds[m].std(ddof=1)], high + [seeds[m].std(ddof=1)]]
    ax.bar(labels, values, yerr=errors, capsize=4, color=["#999999"] * 3 + ["#555555"])
    ax.axhline(main.loc[0, m], color="black", linestyle=":", linewidth=1, label="majority class")
    ax.set_title(title)
    ax.set_ylim(0.4, 0.9)
axes[0].legend(loc="upper left")
save_fig(fig, "model_comparison")

fig, axes = plt.subplots(2, 2, figsize=(config.FIG_WIDTH, 5.6))
for ax, name in zip(axes.ravel(), NAMES):
    cm = confusion_matrix(y, test[name].y_pred)
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
    ax.set_xticks([0, 1], ["not stress", "stress"])
    ax.set_yticks([0, 1], ["not stress", "stress"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(NAMES[name])
save_fig(fig, "confusion_matrices")

fig, axes = plt.subplots(1, 2, figsize=(config.FIG_WIDTH, 3))
for ax, m, title in zip(axes, ["val_loss", "val_macro_f1"], ["Validation loss", "Validation macro-F1"]):
    by_epoch = log.groupby("epoch")[m]
    ax.plot(by_epoch.mean().index, by_epoch.mean(), marker="o", color=config.COLOUR_NOT_STRESS)
    ax.fill_between(by_epoch.mean().index, by_epoch.min(), by_epoch.max(),
                    color=config.COLOUR_NOT_STRESS, alpha=0.2)
    ax.set_xticks(by_epoch.mean().index)
    ax.set_xlabel("Epoch")
    ax.set_title(title)
save_fig(fig, "distilbert_validation_curves")
print("saved results and figures")
