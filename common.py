import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config

PLACEHOLDER = re.compile(r"<\s*url\s*>", re.I)
NON_ALNUM = re.compile(r"[^a-z0-9\s]")
# normalised the same way as the text, so "don't" in the NLTK list becomes "dont"
STOPWORDS = {NON_ALNUM.sub("", w.lower()) for w in stopwords.words("english")} - set(config.NEGATIONS)
lemmatizer = WordNetLemmatizer()
# Times-style serif at 10 pt to match the thesis; Liberation Serif is the metric-compatible font on Colab
plt.rcParams.update({"font.family": "serif", "font.size": 10, "pdf.fonttype": 42,
                     "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"]})


def text_min(text):
    """Remove Dreaddit's <url> placeholder and collapse whitespace."""
    return " ".join(PLACEHOLDER.sub(" ", text).split())


def text_clean(text):
    """The July classical pipeline: normalise, drop stop words (keeping negations), lemmatise."""
    t = PLACEHOLDER.sub(" ", text).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"[*_`~>#]+", " ", t)
    t = NON_ALNUM.sub(" ", t)
    words = [w for w in t.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(lemmatizer.lemmatize(w) for w in words)


def save_fig(fig, name):
    """Save a figure as 300-dpi PNG and PDF in figures/."""
    config.FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"{name}.png", dpi=300)
    # no timestamp in the PDF, so reruns give identical files
    fig.savefig(config.FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def read_selection():
    """Return (preprocessing level, best classical model) as chosen by 02_classical.py."""
    text = (config.RESULTS_IN / "classical_selection.txt").read_text()
    return text.split("preprocessing level: ")[1].split()[0], text.split("best classical model: ")[1].split()[0]


def test_predictions(name):
    """Test-set rows of results/predictions/{name}.csv, indexed by id."""
    preds = pd.read_csv(config.RESULTS_IN / "predictions" / f"{name}.csv").set_index("id")
    return preds[preds.split == "test"]


def agreement_groups(pred_c, pred_d):
    """Label each test item by which of the classical model and DistilBERT got it right."""
    c_right = pred_c.y_pred == pred_c.y_true
    d_right = (pred_d.y_pred == pred_d.y_true).loc[pred_c.index]
    labels = np.select([c_right & d_right, ~c_right & ~d_right, d_right],
                       ["both_right", "both_wrong", "distilbert_only_right"], "classical_only_right")
    return pd.Series(labels, index=pred_c.index, name="group")


def classical_scorer(name, level):
    """Return a function mapping raw strings to n x 2 class scores for a saved classical model."""
    pipe = joblib.load(config.MODELS / f"{name}.joblib")
    prepare = {"raw": lambda t: t, "minimal": text_min, "full": text_clean}[level]

    def scores(strings):
        cleaned = [prepare(s) for s in strings]
        if hasattr(pipe, "predict_proba"):
            return pipe.predict_proba(cleaned)
        s = 1 / (1 + np.exp(-pipe.decision_function(cleaned)))
        return np.column_stack([1 - s, s])
    return scores


def distilbert_scorer(device):
    """Return a function mapping raw strings to n x 2 softmax scores for DistilBERT seed 42."""
    tokenizer = AutoTokenizer.from_pretrained(config.MODELS / "distilbert_seed42")
    model = AutoModelForSequenceClassification.from_pretrained(config.MODELS / "distilbert_seed42")
    model.to(device).eval()

    def scores(strings):
        out = []
        with torch.no_grad():
            for i in range(0, len(strings), 64):
                batch = tokenizer([text_min(s) for s in strings[i:i + 64]], truncation=True,
                                  max_length=config.MAX_LEN, padding=True, return_tensors="pt").to(device)
                out.append(torch.softmax(model(**batch).logits, dim=-1).cpu().numpy())
        return np.concatenate(out)
    return scores
