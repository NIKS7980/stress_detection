"""Run the pipeline stages in order, stopping at the first failure.

    .venv/bin/python run_all.py                # every stage; GPU stages only if a GPU is present
    .venv/bin/python run_all.py --from 4       # start at stage 04
    .venv/bin/python run_all.py --check-data   # also run 00 (re-downloads Dreaddit to check the local copy)

Without a GPU, stages 03 and 05 are skipped when their stored outputs already exist
(e.g. copied back from Colab), and the run stops if they do not.
"""
import argparse
import subprocess
import sys
import time

import config

STAGES = [
    ("00_get_dreaddit.py", None),
    ("01_prepare_data.py", None),
    ("02_classical.py", None),
    ("03_transformer.py", [config.RESULTS / "predictions" / f"distilbert_seed{s}.csv" for s in config.SEEDS]
                          + [config.DISTILBERT_DIR]),
    ("04_compare.py", None),
    ("05_explain.py", [config.RESULTS / "explanation_eval.csv"]),
    ("06_errors.py", None),
    ("07_report_assets.py", None),
]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--from", dest="start", type=int, default=1, help="first stage number to run (default 1)")
parser.add_argument("--check-data", action="store_true", help="also run stage 00, which needs internet access")
args = parser.parse_args()

import torch  # imported after argument parsing so --help is instant

has_gpu = torch.cuda.is_available()
print("GPU available:", has_gpu)

for script, gpu_outputs in STAGES:
    number = int(script[:2])
    if number < args.start or (number == 0 and not args.check_data):
        continue
    if not (config.ROOT / script).exists():
        print(f"skip {script}: file not found")
        continue
    if gpu_outputs and not has_gpu:
        missing = [p for p in gpu_outputs if not p.exists()]
        if missing:
            sys.exit(f"stop at {script}: it needs a GPU and its outputs are missing "
                     f"({', '.join(p.name for p in missing)}). Run it on Colab (see README) and copy them back.")
        print(f"skip {script}: no GPU, using stored outputs")
        continue

    print(f"\n=== {script} ===", flush=True)
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script], cwd=config.ROOT)
    if result.returncode != 0:
        sys.exit(f"stop: {script} failed with exit code {result.returncode}")
    print(f"=== {script} done in {time.perf_counter() - start:.0f} s ===")

print("\nall stages finished")
