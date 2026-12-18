import json
import os
import sys

from datasets import load_dataset, get_dataset_config_names, get_dataset_split_names

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78


def line(label, value):
    print(f"{label:<30} {value}")


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP)


OUT_DIR = os.path.join("data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "indic_ragsuite_ta_samples.json")

REPO_ID = "ai4bharat/Indic-Rag-Suite"
CONFIG = "ta"

print(SEP)
print("STEP 5 - Indic-Rag-Suite  |  config = ta")
print(SEP)

section("[1] Available configs on the Hub")
try:
    configs = get_dataset_config_names(REPO_ID)
    line("Total configs", len(configs))
    print(configs)
except Exception as exc:
    print(f"FAILED: {type(exc).__name__}: {exc}")
    configs = []

section("[2] Split names for config 'ta'")
try:
    splits = get_dataset_split_names(REPO_ID, CONFIG)
    line("Splits", splits)
except Exception as exc:
    print(f"FAILED: {type(exc).__name__}: {exc}")
    splits = []

section("[3] Loading dataset (this can take a few minutes)")
try:
    ds = load_dataset(REPO_ID, CONFIG)
except Exception as exc:
    print(f"\nLOAD FAILED: {type(exc).__name__}: {exc}")
    raise

section("[4] Split sizes")
for split_name in ds:
    line(f"'{split_name}'", f"{len(ds[split_name]):,} rows")
line("TOTAL", f"{sum(len(ds[s]) for s in ds):,} rows")

section("[5] Schema / column names")
for split_name in ds:
    print(f"\n--- '{split_name}' ---")
    features = ds[split_name].features
    line("Number of columns", len(features))
    for col_name, feat in features.items():
        if hasattr(feat, "dtype") and not isinstance(getattr(feat, "feature", None), object):
            pass
        descr = ""
        nested = getattr(feat, "feature", None)
        if nested is not None:
            descr = f" -> {type(nested).__name__}"
            if hasattr(nested, "feature"):
                descr += f" -> {type(nested.feature).__name__}"
        print(f"  {col_name:<34} {type(feat).__name__:<16} dtype={getattr(feat, 'dtype', 'n/a')}{descr}")

print("\nFirst feature in full repr:")
print(ds[list(ds)[0]].features)

section("[6] Number of Tamil (ta) rows")
train_split = "train" if "train" in ds else list(ds)[0]
line("Using split", f"'{train_split}'")
line("Tamil row count", f"{len(ds[train_split]):,}")

section("[7] 3 full sample rows")
samples = []
for i in range(3):
    row = ds[train_split][i]
    samples.append(row)
    print("\n" + "-" * 78)
    print(f"SAMPLE {i + 1}  (all fields, full untruncated text)")
    print("-" * 78)
    for key, value in row.items():
        print(f"\n### {key}  [type={type(value).__name__}]")
        if isinstance(value, str):
            print(value if value.strip() else "(empty string)")
        elif isinstance(value, (list, tuple)):
            print(f"(list of {len(value)})")
            for j, item in enumerate(value):
                if isinstance(item, str):
                    print(f"  [{j}] {item}")
                elif isinstance(item, dict):
                    print(f"  [{j}] dict keys={list(item.keys())}")
                    for k2, v2 in item.items():
                        print(f"        {k2}: {v2}")
                else:
                    print(f"  [{j}] {item}")
        elif isinstance(value, dict):
            print(f"(dict keys={list(value.keys())})")
            for k2, v2 in value.items():
                print(f"  {k2}: {v2}")
        else:
            print(value)
    print("-" * 78)

section("[8] Saving 3 samples to disk")
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(samples, f, ensure_ascii=False, indent=2)
line("Saved to", OUT_PATH)
line("File size", f"{os.path.getsize(OUT_PATH) / 1024:.1f} KiB")
line("Samples written", len(samples))

print("\n" + SEP)
print("STEP 5 COMPLETE")
print(SEP)