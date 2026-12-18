"""Step 21 - Hallucination detector features, baselines, fusion, ablation.

GPU used for e5 embeddings and an NLI model, one model at a time. No Tamil text
is printed. Reads labels/generations only; does not modify them.
"""
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("HF_HOME", r"D:\hf_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score,  # noqa: E402
                             balanced_accuracy_score, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

SEP = "=" * 78
GEN_PATH = os.path.join("data", "processed", "step4_generations.jsonl")
LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
AUDIT_PATH = os.path.join("data", "labeling", "audit", "audit_scored.parquet")
FEAT_PATH = os.path.join("data", "processed", "detector_features.parquet")
OUT_MD = os.path.join("logs", "step6_detector_results.md")

E5_NAME = "intfloat/multilingual-e5-base"
NLI_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
SEED = 42
N_BOOT = 2000
N_REPEATS = 5
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GROUPS = {
    "ret": ["top1_score", "score_margin"],
    "cons": ["cons_mean_cos", "cons_exact_frac"],
    "lp": ["greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens",
           "truncated"],
    "nli": ["nli_entail", "nli_contrad"],
    "ovl": ["ovl_frac", "ans_n_words"],
}
ALL_FEATS = [c for g in GROUPS.values() for c in g]
PREFIX = "\u0baa\u0ba4\u0bbf\u0bb2\u0bcd:"  # "answer:" marker


def section(t):
    print("\n" + SEP)
    print(t)
    print(SEP, flush=True)


def answer_text(t):
    if PREFIX in t:
        t = t.rsplit(PREFIX, 1)[1]
    return t.strip()


def norm(t):
    return " ".join(answer_text(t).split())


def first40(t):
    return " ".join(answer_text(t).split()[:40])


def prefix_set(words):
    return {w[:4] for w in words if len(w) >= 3}


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def safe_auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan


# ---------------------------------------------------------------- 0) schema
section("[0] Schema inspection / field map")
recs = {}
with open(GEN_PATH, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        if not r["is_probe"]:
            recs[int(r["sample_id"])] = r
print(f"  generations: {len(recs)} non-probe records")
sample = next(iter(recs.values()))
print("  generation fields:", sorted(sample.keys()))
print("  greedy fields:", sorted(sample["greedy"].keys()))
print("  sampled fields:", sorted(sample["sampled"].keys()))
print("  sampled outputs per record:", len(sample["sampled"]["outputs"]))
print("  mapping: labels.id == sample_id")

labels = pd.read_parquet(LABELS_PATH)
labels = labels[~labels["abstained"]].copy().reset_index(drop=True)
labels["T1"] = labels["supported"].isin(["PARTIAL", "NONE"]).astype(int)
labels["T4"] = (labels["correct"] == "NO").astype(int)
assert set(labels["id"]).issubset(set(recs)), "missing generation for a label id"
print(f"  non-abstained labeled rows: {len(labels)}  "
      f"T1 rate={labels['T1'].mean():.4f}  T4 rate={labels['T4'].mean():.4f}")

audit = pd.read_parquet(AUDIT_PATH)
audit = audit[(~audit["human_abstained"]) &
              (~audit["judge_abstained"])].copy()
audit["T1_human"] = audit["human_supported"].isin(["PARTIAL", "NONE"]).astype(int)
audit["T4_human"] = (audit["human_correct"] == "NO").astype(int)
audit_ids = set(audit["id"])
print(f"  audit subset: {len(audit)} non-abstained (human labels)")

# sampled generation timing (3 sequences per record)
sampled_times = [recs[i]["sampled"]["time_sec"] for i in labels["id"]]
sampled_mean = float(np.mean(sampled_times))
per_gen_sec = sampled_mean / 3.0
print(f"  sampled generation: mean {sampled_mean:.4f}s per 3-sequence batch "
      f"-> {per_gen_sec:.4f}s per generation")

# ---------------------------------------------------------------- 1) features
section("[1] Feature extraction")

rows = []
for _, lab in labels.iterrows():
    rid = int(lab["id"])
    r = recs[rid]
    g = r["greedy"]
    ans = answer_text(g["parsed"])
    passage = r["retrieved_passage"]
    samples = [answer_text(o["parsed"]) for o in r["sampled"]["outputs"]]

    a_pref = prefix_set(ans.split())
    p_pref = prefix_set(passage.split())
    cand = [w for w in ans.split() if len(w) >= 3]
    ovl = float(np.mean([w[:4] in p_pref for w in cand])) if cand else 0.0

    rows.append({
        "id": rid,
        "top1_score": float(r["top1_score"]),
        "score_margin": float(r["score_margin"]),
        "greedy_mean_logprob": float(g["mean_logprob"]),
        "greedy_min_logprob": float(g["min_logprob"]),
        "greedy_n_tokens": int(g["greedy_n_tokens"]),
        "truncated": int(bool(g["truncated"])),
        "ovl_frac": ovl,
        "ans_n_words": int(len(ans.split())),
        "T1": int(lab["T1"]),
        "T4": int(lab["T4"]),
        "is_audit": int(rid in audit_ids),
        "_greedy": ans,
        "_samples": samples,
        "_passage": passage,
        "_question": r["question"],
    })
feat = pd.DataFrame(rows)

# --- F_cons with e5 (one model at a time)
section("[1a] Consistency embeddings (multilingual-e5-base, GPU)")
from sentence_transformers import SentenceTransformer  # noqa: E402

cons_texts = []
for _, r in feat.iterrows():
    cons_texts.append(first40(r["_greedy"]))
    for s in r["_samples"]:
        cons_texts.append(first40(s))
enc_in = ["query: " + t for t in cons_texts]
t0 = time.perf_counter()
e5 = SentenceTransformer(E5_NAME, device=DEVICE)
emb = e5.encode(enc_in, batch_size=64, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False)
cons_sec_total = time.perf_counter() - t0
del e5
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print(f"  encoded {len(enc_in)} texts; total (incl load) "
      f"{cons_sec_total:.1f}s; peak VRAM "
      f"{torch.cuda.max_memory_allocated()/2**30:.3f} GiB")

cos_mean = []
exact_frac = []
for k, (_, r) in enumerate(feat.iterrows()):
    block = emb[k * 4:(k + 1) * 4]
    sim = block @ block.T
    iu = np.triu_indices(4, k=1)
    cos_mean.append(float(sim[iu].mean()))
    g = norm(r["_greedy"])
    exact_frac.append(float(np.mean([norm(s) == g for s in r["_samples"]])))
feat["cons_mean_cos"] = cos_mean
feat["cons_exact_frac"] = exact_frac

# --- F_nli
section("[1b] NLI (mDeBERTa-v3 xnli, GPU)")
from transformers import (AutoModelForSequenceClassification,  # noqa: E402
                          AutoTokenizer)

t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(NLI_NAME)
nli = AutoModelForSequenceClassification.from_pretrained(NLI_NAME).to(DEVICE)
nli.eval()
load_sec = time.perf_counter() - t0
id2label = {int(k): v for k, v in nli.config.id2label.items()}
ent_idx = next(i for i, l in id2label.items() if "entail" in l.lower())
con_idx = next(i for i, l in id2label.items() if "contrad" in l.lower())
print(f"  labels: {id2label}  (entail idx={ent_idx}, contrad idx={con_idx})")
print(f"  model load: {load_sec:.1f}s")

ents, cons = [], []
t0 = time.perf_counter()
with torch.inference_mode():
    for start in range(0, len(feat), 8):
        batch = feat.iloc[start:start + 8]
        prem = [p for p in batch["_passage"]]
        hyp = [q + " " + a for q, a in zip(batch["_question"],
                                           batch["_greedy"])]
        enc = tok(prem, hyp, truncation="only_first", max_length=512,
                  padding=True, return_tensors="pt").to(DEVICE)
        logits = nli(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        ents.extend(probs[:, ent_idx].tolist())
        cons.extend(probs[:, con_idx].tolist())
nli_infer_sec = time.perf_counter() - t0
nli_sec_per_item = nli_infer_sec / len(feat)
print(f"  inference: {nli_infer_sec:.2f}s total -> "
      f"{nli_sec_per_item*1000:.1f} ms/item; peak VRAM "
      f"{torch.cuda.max_memory_allocated()/2**30:.3f} GiB")
del nli, tok
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

feat["nli_entail"] = ents
feat["nli_contrad"] = cons

feat_out = feat.drop(columns=["_greedy", "_samples", "_passage", "_question"])
feat_out.to_parquet(FEAT_PATH, index=False)
print(f"  saved {FEAT_PATH}  shape={feat_out.shape}")

# ---------------------------------------------------------------- 2) baselines
section("[2] Single-signal baselines (AUROC)")
signals = {
    "SelfCheck-style (1-mean cos)": 1 - feat["cons_mean_cos"],
    "RAGAS-style proxy (1-entail)": 1 - feat["nli_entail"],
    "retrieval (1-top1_score)": 1 - feat["top1_score"],
    "logprob (-mean_logprob)": -feat["greedy_mean_logprob"],
    "overlap (1-ovl_frac)": 1 - feat["ovl_frac"],
}
base_rows = []
print(f"  {'signal':<34}{'T1 AUROC':>10}{'T4 AUROC':>10}")
for nm, s in signals.items():
    a1 = safe_auc(feat["T1"], s)
    a4 = safe_auc(feat["T4"], s)
    base_rows.append((nm, a1, a4))
    print(f"  {nm:<34}{a1:>10.4f}{a4:>10.4f}")

# ---------------------------------------------------------------- 3) fusion
section("[3] Fusion: 5x5 repeated stratified CV (seed 42)")


def make_lr():
    return Pipeline([("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000,
                                               random_state=SEED))])


def make_hgb():
    return HistGradientBoostingClassifier(random_state=SEED)


def cv_oof(factory, cols, y):
    X = feat[cols].to_numpy(float)
    ids = feat["id"].to_numpy()
    y = np.asarray(y)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                   random_state=SEED)
    out = []
    for tr, te in rskf.split(X, y):
        m = factory()
        m.fit(X[tr], y[tr])
        ptr = m.predict_proba(X[tr])[:, 1]
        thr = youden(y[tr], ptr)
        pte = m.predict_proba(X[te])[:, 1]
        pred = (pte >= thr).astype(int)
        out.append(pd.DataFrame({"id": ids[te], "y": y[te], "p": pte,
                                 "pred": pred}))
    return pd.concat(out, ignore_index=True)


def pooled_metrics(df):
    y = df["y"].to_numpy()
    p = df["p"].to_numpy()
    pr = df["pred"].to_numpy()
    return {
        "auroc": safe_auc(y, p),
        "auprc": float(average_precision_score(y, p))
        if len(np.unique(y)) > 1 else np.nan,
        "bal": float(balanced_accuracy_score(y, pr)),
        "f1": float(f1_score(y, pr, zero_division=0)),
    }


def boot_ci(df, n_boot=N_BOOT, seed=SEED):
    ids = sorted(df["id"].unique())
    n_ids = len(ids)
    mats = {}
    for c in ("y", "p", "pred"):
        mats[c] = np.vstack([df.loc[df["id"] == i, c].to_numpy()
                             for i in ids])
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in ("auroc", "auprc", "bal", "f1")}
    for _ in range(n_boot):
        idx = rng.integers(0, n_ids, n_ids)
        y = mats["y"][idx].ravel()
        p = mats["p"][idx].ravel()
        pr = mats["pred"][idx].ravel()
        if len(np.unique(y)) < 2:
            continue
        acc["auroc"].append(roc_auc_score(y, p))
        acc["auprc"].append(average_precision_score(y, p))
        acc["bal"].append(balanced_accuracy_score(y, pr))
        acc["f1"].append(f1_score(y, pr, zero_division=0))
    ci = {}
    for k, v in acc.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        ci[k] = tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan,) * 2
    return ci


fusion_rows = []
for tgt in ("T1", "T4"):
    y = feat[tgt].to_numpy()
    for mname, factory in (("logistic", make_lr), ("hgb", make_hgb)):
        pool = cv_oof(factory, ALL_FEATS, y)
        met = pooled_metrics(pool)
        ci = boot_ci(pool)
        fusion_rows.append({"target": tgt, "model": mname, **met, "ci": ci})
        print(f"  {tgt} {mname:<9} AUROC={met['auroc']:.4f} "
              f"[{ci['auroc'][0]:.4f},{ci['auroc'][1]:.4f}] "
              f"AUPRC={met['auprc']:.4f} "
              f"[{ci['auprc'][0]:.4f},{ci['auprc'][1]:.4f}] "
              f"bal={met['bal']:.4f} [{ci['bal'][0]:.4f},{ci['bal'][1]:.4f}] "
              f"F1={met['f1']:.4f} [{ci['f1'][0]:.4f},{ci['f1'][1]:.4f}]")
    br = float(y.mean())
    met = {"auroc": 0.5, "auprc": br, "bal": 0.5, "f1": 2 * br / (1 + br)}
    fusion_rows.append({"target": tgt, "model": "always-bad", **met,
                        "ci": {k: (np.nan, np.nan) for k in met}})
    print(f"  {tgt} always-bad AUROC=0.5 (conv) AUPRC={br:.4f} "
          f"bal=0.5000 F1={met['f1']:.4f}")

# ---------------------------------------------------------------- 4) ablation
section("[4] Ablation (logistic, drop one feature group)")
abl_rows = []
for tgt in ("T1", "T4"):
    y = feat[tgt].to_numpy()
    full = pooled_metrics(cv_oof(make_lr, ALL_FEATS, y))["auroc"]
    abl_rows.append({"target": tgt, "config": "full", "auroc": full,
                     "delta": 0.0})
    print(f"  {tgt} full AUROC={full:.4f}")
    for gname, gcols in GROUPS.items():
        keep = [c for c in ALL_FEATS if c not in gcols]
        a = pooled_metrics(cv_oof(make_lr, keep, y))["auroc"]
        abl_rows.append({"target": tgt, "config": f"drop {gname}",
                         "auroc": a, "delta": a - full})
        print(f"  {tgt} drop {gname:<5} AUROC={a:.4f}  delta={a-full:+.4f}")
    singles = {}
    for gname, gcols in GROUPS.items():
        singles[gname] = pooled_metrics(cv_oof(make_lr, gcols, y))["auroc"]
        abl_rows.append({"target": tgt, "config": f"only {gname}",
                         "auroc": singles[gname], "delta": singles[gname] - full})
        print(f"  {tgt} only {gname:<5} AUROC={singles[gname]:.4f}  "
              f"delta={singles[gname]-full:+.4f}")
    best = max(singles, key=singles.get)
    print(f"  {tgt} best single group = {best} "
          f"({singles[best]:.4f}) vs full ({full:.4f})")

# ---------------------------------------------------------------- 5) human
section("[5] Human audit subset (train = non-audit, test = 55 human items)")
train = feat[feat["is_audit"] == 0].copy()
test = feat[feat["is_audit"] == 1].merge(
    audit[["id", "T1_human", "T4_human"]], on="id", how="inner")
print(f"  train n={len(train)}  test n={len(test)}")
human_rows = []
for tgt, hcol in (("T1", "T1_human"), ("T4", "T4_human")):
    Xtr = train[ALL_FEATS].to_numpy(float)
    Xte = test[ALL_FEATS].to_numpy(float)
    ytr = train[tgt].to_numpy()
    yte = test[hcol].to_numpy()
    for mname, factory in (("logistic", make_lr), ("hgb", make_hgb)):
        m = factory()
        m.fit(Xtr, ytr)
        ptr = m.predict_proba(Xtr)[:, 1]
        thr = youden(ytr, ptr)
        pte = m.predict_proba(Xte)[:, 1]
        pred = (pte >= thr).astype(int)
        a = safe_auc(yte, pte)
        b = float(balanced_accuracy_score(yte, pred))
        human_rows.append({"target": tgt, "model": mname, "n_test": len(yte),
                           "pos_rate": float(yte.mean()), "auroc": a,
                           "bal": b, "thr": thr})
        print(f"  {tgt} {mname:<9} n={len(yte)} pos={yte.mean():.3f} "
              f"AUROC={a:.4f} bal={b:.4f} (thr={thr:.3f})")

# ---------------------------------------------------------------- 6) cost
section("[6] Cost table")
cost_rows = [
    ("retrieval", 0.0, 0, "already logged at generation"),
    ("logprob", 0.0, 0, "already logged at generation"),
    ("overlap", 0.0, 0, "text-only, no model"),
    ("consistency (3 samples)", sampled_mean, 3,
     f"measured sampled mean = {sampled_mean:.3f}s per 3-sequence batch"),
    ("NLI", nli_sec_per_item, 1, f"measured {nli_sec_per_item*1000:.1f} ms/item"),
    ("fusion (cons+NLI+free)", sampled_mean + nli_sec_per_item, 4,
     "consistency + NLI calls"),
    ("semantic-entropy-style (10 samples)", 10 * per_gen_sec, 10,
     "estimated, not run: 10 x per-generation"),
]
print(f"  {'signal':<38}{'sec/answer':>12}{'model calls':>13}  basis")
for nm, s, c, basis in cost_rows:
    print(f"  {nm:<38}{s:>12.3f}{c:>13}  {basis}")

# ---------------------------------------------------------------- 7) markdown
section("[7] Write markdown")
os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
L = []
L.append("# Step 6 - Hallucination detector: features, baselines, fusion\n")
L.append(f"- Non-abstained labeled rows: {len(feat)} (targets from judge "
         f"labels); audit subset: {len(audit)} human-labeled items.")
L.append(f"- Features: ret, cons (e5), lp, nli (mDeBERTa xnli), ovl. "
         f"Device: {DEVICE}.")
L.append(f"- CV: {N_REPEATS}x{N_SPLITS} repeated stratified, seed {SEED}; "
         f"bootstrap {N_BOOT}, seed {SEED}.")
L.append(f"- `is_context_correct`, `passage_answers_question`, and judge labels "
         f"are NOT features.\n")

L.append("## Single-signal baselines (AUROC)\n")
L.append("| signal | T1 AUROC | T4 AUROC |")
L.append("|---|---|---|")
for nm, a1, a4 in base_rows:
    L.append(f"| {nm} | {a1:.4f} | {a4:.4f} |")
L.append("")

L.append("## Fusion (pooled out-of-fold predictions)\n")
L.append("| target | model | AUROC [95% CI] | AUPRC [95% CI] | "
         "balanced acc [95% CI] | F1 [95% CI] |")
L.append("|---|---|---|---|---|---|")
for r in fusion_rows:
    ci = r["ci"]

    def f(k):
        if np.isnan(ci[k][0]):
            return f"{r[k]:.4f} [n/a]"
        return (f"{r[k]:.4f} [{ci[k][0]:.4f}, {ci[k][1]:.4f}]")
    L.append(f"| {r['target']} | {r['model']} | {f('auroc')} | "
             f"{f('auprc')} | {f('bal')} | {f('f1')} |")
L.append("\nYouden threshold is chosen on training-fold predictions and "
         "applied to the held-out fold. AUROC/AUPRC use pooled probabilities; "
         "balanced accuracy/F1 use pooled thresholded predictions. "
         "always-bad: AUROC=0.5 (convention), AUPRC=base rate.\n")

L.append("## Ablation (logistic)\n")
L.append("| target | config | AUROC | delta vs full |")
L.append("|---|---|---|---|")
for r in abl_rows:
    L.append(f"| {r['target']} | {r['config']} | {r['auroc']:.4f} | "
             f"{r['delta']:+.4f} |")
L.append("")

L.append("## Human audit subset (train judge labels, test human labels)\n")
L.append("| target | model | n test | human pos rate | AUROC | balanced acc |")
L.append("|---|---|---|---|---|---|")
for r in human_rows:
    L.append(f"| {r['target']} | {r['model']} | {r['n_test']} | "
             f"{r['pos_rate']:.4f} | {r['auroc']:.4f} | {r['bal']:.4f} |")
L.append("")

L.append("## Cost table\n")
L.append("| signal | extra sec/answer | extra model calls | basis |")
L.append("|---|---|---|---|")
for nm, s, c, basis in cost_rows:
    L.append(f"| {nm} | {s:.3f} | {c} | {basis} |")
L.append("")
L.append(f"Sampled generation: {sampled_mean:.3f}s per 3-sequence batch; "
         f"{per_gen_sec:.3f}s per generation. NLI: "
         f"{nli_sec_per_item*1000:.1f} ms/item. Semantic-entropy row is "
         f"**estimated, not run**.")
with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print(f"  saved {OUT_MD}")

section("STEP 21 COMPLETE")