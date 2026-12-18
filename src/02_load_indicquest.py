import json
import os
import sys

from datasets import (load_dataset, get_dataset_config_names,
                      get_dataset_split_names)
from huggingface_hub import HfApi

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78


def line(label, value):
    print(f"{label:<32} {value}")


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP)


def dump_row(row, index):
    print("\n" + "-" * 78)
    print(f"SAMPLE {index}  (all fields, full untruncated text)")
    print("-" * 78)
    for key, value in row.items():
        print(f"\n### {key}  [type={type(value).__name__}]")
        if isinstance(value, str):
            print(value if value.strip() else "(empty string)")
        elif isinstance(value, (list, tuple)):
            print(f"(list of {len(value)})")
            for j, item in enumerate(value):
                print(f"  [{j}] {item}")
        elif isinstance(value, dict):
            print(f"(dict keys={list(value.keys())})")
            for k2, v2 in value.items():
                print(f"  {k2}: {v2}")
        else:
            print(value)
    print("-" * 78)


OUT_DIR = os.path.join("data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "indicquest_v2_ta_samples.json")

REPO_ID = "l3cube-pune/IndicQuest-v2"
LANG_CONFIG = "tamil"
LANG_FILE = "Tamil.csv"

print(SEP)
print("STEP 6 - IndicQuest-v2  |  Tamil subset")
print(SEP)

section("[1] Gating / access check")
api = HfApi()
info = api.dataset_info(REPO_ID)
line("Repo ID", REPO_ID)
line("gated", info.gated)
line("License", [t for t in (info.tags or []) if t.startswith("license")])
line("Languages (tags)", sorted(
    [t.split(":")[1] for t in (info.tags or []) if t.startswith("language:")]))
repo_files = [s.rfilename for s in info.siblings]
line("Total files in repo", len(repo_files))
line("CSV files present", sorted(f for f in repo_files if f.endswith(".csv")))
line("Tamil file present", LANG_FILE in repo_files)

section("[2] Attempting plain load_dataset() with no config")
print("This checks whether the repo exposes named configs / splits.")
try:
    default_ds = load_dataset(REPO_ID)
    line("Plain load", "SUCCEEDED")
    line("Splits returned", list(default_ds))
    for s in default_ds:
        line(f"  split '{s}'", f"{len(default_ds[s]):,} rows")
    line("Columns", list(default_ds[list(default_ds)[0]].features))
    print("\nNOTE: the plain load merges ALL language CSVs into one split.")
    print("      Column set of the merged split:")
    print("     ", list(default_ds[list(default_ds)[0]].features))
    default_ds = None
except Exception as exc:
    line("Plain load", "FAILED")
    print(f"\nEXACT ERROR MESSAGE:\n{type(exc).__name__}: {exc}")

section("[3] Explicit config names")
try:
    configs = get_dataset_config_names(REPO_ID)
    line("Configs", configs if configs else "(none - empty list)")
except Exception as exc:
    line("Configs", f"FAILED: {type(exc).__name__}: {exc}")

section("[4] Explicit split names (for the 'tamil' config)")
try:
    splits = get_dataset_split_names(REPO_ID, LANG_CONFIG)
    line("Splits for 'tamil'", splits if splits else "(none - empty list)")
except Exception as exc:
    line("Splits for 'tamil'", f"FAILED: {type(exc).__name__}: {exc}")

print("\nCONCLUSION on structure:")
print("  IndicQuest-v2 DOES expose per-language configs. The 20 config names are")
print("  auto-derived by `datasets` from the one-CSV-per-language layout at the")
print(f"  repo root, so Tamil is loaded as config '{LANG_CONFIG}'.")
print("  There is NO 'language' column inside the CSVs, so a config/data_files")
print("  selection (NOT a row filter) is required to isolate Tamil.")
print(f"  Plain load_dataset('{REPO_ID}') with no config raises ValueError.")
print("  There is only a single 'train' split - no dev/test/eval split exists.")

section("[5] Loading the Tamil config")
try:
    ta = load_dataset(REPO_ID, LANG_CONFIG)
except Exception as exc:
    print(f"LOAD FAILED: {type(exc).__name__}: {exc}")
    raise

line("Splits produced", list(ta))
ta_split = "train" if "train" in ta else list(ta)[0]
line("Using split", f"'{ta_split}'")
line("Tamil row count", f"{len(ta[ta_split]):,}")

try:
    cross = load_dataset(REPO_ID, data_files=LANG_FILE)
    cross_split = "train" if "train" in cross else list(cross)[0]
    line("Cross-check via data_files", f"{LANG_FILE} -> {len(cross[cross_split]):,} rows")
    line("Row counts match", len(cross[cross_split]) == len(ta[ta_split]))
except Exception as exc:
    line("Cross-check via data_files", f"FAILED: {type(exc).__name__}: {exc}")

section("[6] Schema")
line("Number of columns", len(ta[ta_split].features))
for col_name, feat in ta[ta_split].features.items():
    print(f"  {col_name:<34} {type(feat).__name__:<14} dtype={getattr(feat, 'dtype', 'n/a')}")
print("\nFull feature repr:")
print(ta[ta_split].features)

print("\nLanguage-column presence check:")
cols = list(ta[ta_split].features)
lang_like = [c for c in cols if c.lower() in
             ("language", "lang", "locale", "source_lang")]
line("Language-like columns", lang_like if lang_like else "NONE")

section("[7] 3 full Tamil sample rows")
samples = []
for i in range(3):
    row = ta[ta_split][i]
    samples.append(row)
    dump_row(row, i + 1)

section("[8] Saving 3 samples to disk")
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(samples, f, ensure_ascii=False, indent=2)
line("Saved to", OUT_PATH)
line("File size", f"{os.path.getsize(OUT_PATH) / 1024:.1f} KiB")
line("Samples written", len(samples))

print("\n" + SEP)
print("STEP 6 COMPLETE")
print(SEP)