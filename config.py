from pathlib import Path

ROOT = Path(__file__).resolve().parent
SMOKE_TEST = False

RAW = ROOT / "data" / "raw" / "dreaddit_ready.csv"
PROCESSED = ROOT / "data" / "processed" / "dreaddit_processed.csv"
SPLITS = ROOT / "data" / "processed" / "splits.csv"
RESULTS = ROOT / ("results_smoke" if SMOKE_TEST else "results")
RESULTS_IN = ROOT / "results"  # 05 reads earlier stages' outputs from here, even in smoke mode
FIGURES = RESULTS / "figures" if SMOKE_TEST else ROOT / "figures"
MODELS = ROOT / "models"
DISTILBERT_DIR = (RESULTS if SMOKE_TEST else MODELS) / "distilbert_seed42"

SEED = 42
SEEDS = [42, 43, 44, 45, 46]  # transformer runs; 42 is the primary run
VAL_SIZE = 0.10
CV_FOLDS = 5

TFIDF = dict(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
LR_PARAMS = dict(C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced")
NB_PARAMS = dict(alpha=1.0)
SVM_PARAMS = dict(C=1.0, class_weight="balanced", random_state=SEED)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 512
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
MAX_EPOCHS = 3

N_BOOT = 2000
EXPLAIN_PER_GROUP = 50
SHAP_MAX_EVALS = 500
LIME_SAMPLES = 1000
LIME_FEATURES = 10
CODE_PER_GROUP = 40

GENRE_WORDS = ["survey", "link", "edit", "free", "share", "interested"]
NEGATIONS = ["no", "not", "nor", "none", "never", "nothing", "nobody", "neither", "cannot",
             "dont", "doesnt", "didnt", "cant", "couldnt", "wont", "wouldnt", "shouldnt",
             "isnt", "arent", "wasnt", "werent", "havent", "hasnt", "hadnt", "aint"]

DISPLAY = {"logreg": "Logistic Regression", "nb": "Naive Bayes", "svm": "SVM"}

COLOUR_NOT_STRESS = "#0173B2"
COLOUR_STRESS = "#DE8F05"
FIG_WIDTH = 6.3  # inches, the thesis text width, so figure text prints at its real size
