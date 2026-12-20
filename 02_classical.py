import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config

df = pd.read_csv(config.PROCESSED).drop(columns="split").merge(pd.read_csv(config.SPLITS), on="id")
train, val, test = (df[df.split == s] for s in ["train", "val", "test"])
print("train/val/test:", len(train), len(val), len(test))

LEVELS = {"raw": "text_raw", "minimal": "text_min", "full": "text_clean"}
MODELS = {"logreg": LogisticRegression(**config.LR_PARAMS),
          "nb": MultinomialNB(**config.NB_PARAMS),
          "svm": LinearSVC(**config.SVM_PARAMS)}


def make_pipeline(name):
    return Pipeline([("tfidf", TfidfVectorizer(**config.TFIDF)), ("clf", clone(MODELS[name]))])


# P(stress), or the SVM margin squashed into [0, 1] (not a calibrated probability).
def stress_score(pipe, texts):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(texts)[:, 1]
    return 1 / (1 + np.exp(-pipe.decision_function(texts)))


# the vectoriser sits inside the pipeline, so it is refitted on each training fold
folds = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
rows = []
for level, col in LEVELS.items():
    for name in MODELS:
        cv = cross_validate(make_pipeline(name), train[col], train.label, cv=folds,
                            scoring=["f1_macro", "accuracy"])
        pipe = make_pipeline(name).fit(train[col], train.label)
        test_preds = pipe.predict(test[col])
        rows.append({"level": level, "model": name,
                     "cv_macro_f1_mean": cv["test_f1_macro"].mean(),
                     "cv_macro_f1_sd": cv["test_f1_macro"].std(ddof=1),
                     "cv_accuracy_mean": cv["test_accuracy"].mean(),
                     "cv_accuracy_sd": cv["test_accuracy"].std(ddof=1),
                     "vocab_size": len(pipe.named_steps["tfidf"].vocabulary_),
                     # for reference only, never used for selection
                     "ref_test_accuracy": accuracy_score(test.label, test_preds),
                     "ref_test_macro_f1": f1_score(test.label, test_preds, average="macro")})
ablation = pd.DataFrame(rows)
config.RESULTS.mkdir(exist_ok=True)
ablation.to_csv(config.RESULTS / "ablation_cv.csv", index=False)
print(ablation.round(4).to_string(index=False))

# raw keeps the <url> placeholder, a metadata artefact, so it is not eligible
eligible = ablation[ablation.level.isin(["minimal", "full"])]
level = eligible.groupby("level")["cv_macro_f1_mean"].mean().idxmax()
at_level = ablation[ablation.level == level].sort_values("cv_macro_f1_mean", ascending=False)
best = at_level.iloc[0]["model"]
first, second = at_level.iloc[0], at_level.iloc[1]
tied = first.cv_macro_f1_mean - second.cv_macro_f1_mean < first.cv_macro_f1_sd
decisions = [f"preprocessing level: {level} (highest mean CV macro-F1 over the three models)",
             f"best classical model: {best} (highest mean CV macro-F1 at that level)",
             f"top two within one CV SD: {tied} ({first.model} {first.cv_macro_f1_mean:.4f} "
             f"+/- {first.cv_macro_f1_sd:.4f}, {second.model} {second.cv_macro_f1_mean:.4f})"]
(config.RESULTS / "classical_selection.txt").write_text("\n".join(decisions) + "\n")
print("\n".join(decisions))

col = LEVELS[level]
cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
(config.RESULTS / "predictions").mkdir(exist_ok=True)
config.MODELS.mkdir(exist_ok=True)
metrics, efficiency = [], []
for name in MODELS:
    pipe = make_pipeline(name)
    start = time.perf_counter()
    pipe.fit(train[col], train.label)
    fit_time = time.perf_counter() - start

    start = time.perf_counter()
    pipe.predict(test[col])
    infer_time = time.perf_counter() - start

    preds = pd.concat([pd.DataFrame({"id": part.id, "split": part.split, "y_true": part.label,
                                     "y_pred": pipe.predict(part[col]),
                                     "score": stress_score(pipe, part[col])})
                       for part in [val, test]])
    preds.to_csv(config.RESULTS / "predictions" / f"{name}.csv", index=False)

    for split, part in preds.groupby("split"):
        metrics.append({"model": name, "split": split,
                        "accuracy": accuracy_score(part.y_true, part.y_pred),
                        "macro_f1": f1_score(part.y_true, part.y_pred, average="macro"),
                        "f1_stress": f1_score(part.y_true, part.y_pred),
                        "roc_auc": roc_auc_score(part.y_true, part.score)})

    path = config.MODELS / f"{name}.joblib"
    joblib.dump(pipe, path)
    clf = pipe.named_steps["clf"]
    if name == "nb":
        n_params = clf.feature_log_prob_.size + clf.class_log_prior_.size
    else:
        n_params = clf.coef_.size + clf.intercept_.size
    efficiency.append({"model": name, "train_time_s": fit_time, "test_infer_time_s": infer_time,
                       "device": "cpu", "device_name": cpu, "n_params": n_params,
                       "size_mb": os.path.getsize(path) / 1e6})

metrics = pd.DataFrame(metrics)
metrics.to_csv(config.RESULTS / "metrics_classical.csv", index=False)
print(metrics.round(4).to_string(index=False))

eff_path = config.RESULTS / "efficiency.csv"
efficiency = pd.DataFrame(efficiency)
if eff_path.exists():
    old = pd.read_csv(eff_path)
    efficiency = pd.concat([old[~old.model.isin(MODELS)], efficiency])
efficiency.to_csv(eff_path, index=False)
print(efficiency.round(4).to_string(index=False))

logreg = joblib.load(config.MODELS / "logreg.joblib")
names = logreg.named_steps["tfidf"].get_feature_names_out()
coefs = logreg.named_steps["clf"].coef_[0]
order = np.argsort(coefs)
top = pd.concat([pd.DataFrame({"direction": "stress", "feature": names[order[::-1][:20]],
                               "coef": coefs[order[::-1][:20]]}),
                 pd.DataFrame({"direction": "not stress", "feature": names[order[:20]],
                               "coef": coefs[order[:20]]})])
top.to_csv(config.RESULTS / "logreg_top_features.csv", index=False)
print("saved results to", config.RESULTS)
