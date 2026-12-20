# Stress detection on Dreaddit: classical models vs DistilBERT

## Setup

```
python3.12 -m venv .venv            # Python 3.12, to match Colab
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build locally
.venv/bin/python -c "import nltk; [nltk.download(p) for p in ['stopwords', 'wordnet', 'omw-1.4']]"
```

On Colab, torch is preinstalled.

## Run order

| Script | Device | What it does |
|---|---|---|
| `00_get_dreaddit.py` | CPU | rebuilds Dreaddit from Hugging Face and checks it equals `data/raw/dreaddit_ready.csv` |
| `01_prepare_data.py` | CPU, ~30 s | text columns, train/val/test split, dataset summary, leakage audit, environment, Ch 3 figures |
| `02_classical.py` | CPU, ~40 s | 5-fold CV ablation, preprocessing and best-model selection, final LR/NB/SVM, predictions, efficiency |
| `03_transformer.py` | **GPU**, ~15-25 min on a T4 | DistilBERT, 5 seeds, epoch chosen on validation; predictions, training log, efficiency, seed-42 model |
| `04_compare.py` | CPU, ~10 s | main results table, per-seed table, confusion matrices, bootstrap CIs, McNemar per seed, leakage sensitivity, efficiency, Ch 5 figures |
| `05_explain.py` | **GPU**, roughly 30-60 min on a T4 (estimate) | SHAP and LIME for best classical model and DistilBERT seed 42 on 194 test items, global importance, explanation evaluation, genre-word check |
| `06_errors.py` | CPU, ~2 min | error partition, per-subreddit and length breakdown, genre masking test, item flags, coding sheet (and its summary once coded) |
| `07_report_assets.py` | CPU, ~5 s | every thesis table (`thesis/tables/`), `thesis/numbers.tex`, figure PDFs copied to `thesis/figures/` |

## Smoke test (any script that needs a GPU)

Set `SMOKE_TEST = True` in `config.py` and run the script locally on CPU. It uses 64 items per split
and 1 epoch, and writes to `results_smoke/`. Delete that folder afterwards and set `SMOKE_TEST` back to `False`.

## Running the GPU stages on Colab or Kaggle

Scripts 01 and 02 must already have been run locally, because the GPU stages read
`data/processed/` and `results/`. Make an upload zip from the project folder:

```
zip -r stress-thesis.zip . -x ".venv/*" ".git/*" "inputs/*" "models/*"
```

### Google Colab

1. Upload `stress-thesis.zip` to Google Drive (e.g. `MyDrive/`).
2. In a new notebook: Runtime > Change runtime type > T4 GPU.
3. Run these cells:

```
from google.colab import drive
drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/stress-thesis
!unzip -o -q /content/drive/MyDrive/stress-thesis.zip -d /content/drive/MyDrive/stress-thesis
%cd /content/drive/MyDrive/stress-thesis
!pip install -q -r requirements.txt
```

pip prints a "dependency conflicts" error about `google-colab`, `numba` and `sklearn-compat`. It is safe to ignore: those are Colab's own preinstalled packages and none of the scripts use them. Use Runtime > Restart session and then run the `%cd` cell again.

```
!python 03_transformer.py
```

4. Because the folder is on Drive, the outputs are written there. Download them and copy them into the
   local project:
   `results/predictions/distilbert_seed*.csv`, `results/transformer_log.csv`, `results/efficiency.csv`
   and the folder `models/distilbert_seed42/`.

### Kaggle

1. Create a new dataset (Datasets > New Dataset) and upload `stress-thesis.zip`. Kaggle unzips it.
   **Keep the dataset Private:** it contains Reddit post text (ethics constraint).
2. Create a new notebook, add the dataset (Add Input), and in Settings set Accelerator = GPU T4 x1 and
   Internet = On.
3. The input is read-only, so copy it into the working folder first:

```
!cp -r /kaggle/input/stress-thesis /kaggle/working/stress-thesis
%cd /kaggle/working/stress-thesis
!pip install -q -r requirements.txt
!python 03_transformer.py
!zip -r /kaggle/working/gpu_outputs.zip results models/distilbert_seed42
```

4. Download `gpu_outputs.zip` from the Output panel and unzip it into the local project
   (it overwrites `results/efficiency.csv` with a version that contains the classical rows too).

The dataset path under `/kaggle/input/` may differ; check it with `!ls /kaggle/input`.

### Stage 5 (`05_explain.py`) on Colab

The DistilBERT model from Stage 3 is already in `MyDrive/stress-thesis/models/distilbert_seed42/`.
Make a new upload zip that leaves it out but includes the classical models:

```
zip -r stress-thesis.zip . -x ".venv/*" ".git/*" "inputs/*" "models/distilbert_seed42/*" "*.zip"
```

Upload it to My Drive (replace the old one), select a T4 GPU, and run:

```
from google.colab import drive
drive.mount("/content/drive")
!unzip -o -q /content/drive/MyDrive/stress-thesis.zip -d /content/drive/MyDrive/stress-thesis
%cd /content/drive/MyDrive/stress-thesis
!pip install -q -r requirements.txt
!python -c "import nltk; [nltk.download(p, quiet=True) for p in ['stopwords', 'wordnet', 'omw-1.4']]"
```

Restart the session, run `%cd /content/drive/MyDrive/stress-thesis` again, then `!python 05_explain.py`.
Copy back `results/explain_sample.csv`, `results/shap_*.csv`, `results/lime_*.csv`,
`results/global_importance.csv`, `results/explanation_eval.csv`, `results/genre_attribution.csv`,
and the three figures (`figures/shap_global_top20.*`, `figures/shap_vs_lime.*`, `figures/deletion_test.*`).
`results/shap_*.csv` contain every word of each explained post in order, so they are git-ignored.

## Filling the two thesis CSVs

`07_report_assets.py` creates `thesis/lit_table.csv` and `thesis/benchmark.csv` with headers only, and never
overwrites them. Fill them from the papers, then re-run 07.

- `lit_table.csv`: `authors, year, dataset, preprocessing, algorithms, metrics, main_findings, limitations`.
  Quote any cell that contains a comma.
- `benchmark.csv`: `paper, year, model, split_used, metric, value, notes`. `metric` must be one of
  `accuracy`, `macro_f1`, `f1_stress`, `f1_not_stress`, `macro_precision`, `macro_recall`, `roc_auc`,
  so that 07 can add this study's rows in the same metric. `value` is a proportion (0.80, not 80).

## Building the thesis

The thesis lives in `thesis/`: `main.tex` only `\input`s `preamble.tex`, `chapters/*.tex`, the generated
`tables/*.tex` and `numbers.tex`. Never hand-edit `tables/` or `numbers.tex`; re-run 07 instead.

- Overleaf: upload the whole `thesis/` folder (zip it without `_scratch/`), set the compiler to pdfLaTeX. Overleaf
  runs biber for the bibliography automatically.
- Locally: `cd thesis && latexmk -pdf main.tex`. This needs biber and biblatex
  (`sudo apt install biber texlive-bibtex-extra` on Debian/Kali).
- `\todo{}` notes mark everything Nikesh still has to write or check. For the final build change
  `\usepackage{todonotes}` to `\usepackage[disable]{todonotes}` in `preamble.tex`; there must be no todos left.
- `refs.bib` comes from the July reference list only (plus DeYoung et al. 2020 for the deletion test). Every entry
  is marked `% VERIFY`.
- `thesis/_scratch/` (git-ignored) holds the text extracted from the July docx, used as raw material for the port.

## Where each table and figure comes from

| Output | Script |
|---|---|
| `figures/class_balance`, `subreddit_counts`, `token_lengths`; `results/dataset_summary.csv`, `leakage_audit.csv`, `leaked_test_ids.csv`, `environment.csv` | `01_prepare_data.py` |
| `results/ablation_cv.csv`, `classical_selection.txt`, `metrics_classical.csv`, `logreg_top_features.csv`, `predictions/{logreg,nb,svm}.csv`, classical rows of `efficiency.csv` | `02_classical.py` |
| `results/predictions/distilbert_seed*.csv`, `transformer_log.csv`, DistilBERT rows of `efficiency.csv`, `models/distilbert_seed42/` | `03_transformer.py` (GPU) |
| `figures/model_comparison`, `confusion_matrices`, `distilbert_validation_curves`; `results/main_results.csv`, `distilbert_seeds.csv`, `confusion.csv`, `bootstrap_ci.csv`, `mcnemar.csv`, `sensitivity.csv`, `efficiency_summary.csv` | `04_compare.py` |
| `figures/shap_global_top20`, `shap_vs_lime`, `deletion_test`; `results/explain_sample.csv`, `shap_*.csv` (git-ignored), `lime_*.csv`, `global_importance.csv`, `explanation_eval.csv`, `genre_attribution.csv` | `05_explain.py` (GPU) |
| `figures/per_subreddit_error` (and `error_coding` once coded); `results/error_partition.csv`, `error_types.csv`, `per_subreddit.csv`, `per_length.csv`, `genre_masking.csv`, `test_flags.csv`, `flags_by_group.csv`, `error_coding_sheet.csv` (git-ignored) | `06_errors.py` |
| `thesis/tables/*.tex`, `thesis/numbers.tex`, `thesis/figures/*.pdf` | `07_report_assets.py` |

Only the wall-clock timings in `efficiency.csv` change between runs. Everything else reproduces exactly



