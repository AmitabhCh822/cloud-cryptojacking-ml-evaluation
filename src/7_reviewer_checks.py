"""Additional analyses added for the ICIDST 2026 camera-ready version.

1. Majority-class baseline on both datasets (Tables 2 and 3).
2. 95% Wilson intervals for accuracy and McNemar tests on paired predictions.
3. Prediction agreement among the DS2OS models and the number of distinct
   value combinations of the five retained features.
4. Cross-fitted leakage score: lookup table built on the training partition,
   scored on the test partition (Section 2.4).
5. NSL-KDD holdout split into normal, seen-family and novel-family records,
   compared with the random split (Section 4.4).
6. Batch prediction cost per sample.

Output
    results/metrics/reviewer_checks.json

Usage:
    python src/7_reviewer_checks.py

Author: Amitabh Chakravorty
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score
from sklearn.model_selection import train_test_split
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

from common import (
    DS2OS_TARGET, METRICS, SEED, TEST_SIZE, build_models, ds2os_features,
    ds2os_split, ds2os_target, ensure_dirs, load_ds2os, load_nsl,
    log_environment, nsl_encode, scale,
)


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return [round(lo, 4), round(hi, 4)]


def mcnemar_test(y, a, b):
    ca, cb = a == y, b == y
    only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
    if only_a + only_b == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    r = mcnemar([[0, only_a], [only_b, 0]], exact=(only_a + only_b) < 50, correction=True)
    return {"a_only": only_a, "b_only": only_b, "p": float(r.pvalue)}


def fit_predict(X_tr, y_tr, X_te):
    preds, cost = {}, {}
    for name, model in build_models().items():
        model.fit(X_tr, y_tr)
        t0 = time.perf_counter()
        preds[name] = model.predict(X_te)
        cost[name] = (time.perf_counter() - t0) / len(X_te) * 1e6
    return preds, cost


def majority(y):
    p = np.zeros_like(y)
    return {"accuracy": float((p == y).mean()),
            "f1_weighted": f1_score(y, p, average="weighted", zero_division=0),
            "precision_weighted": precision_score(y, p, average="weighted", zero_division=0)}


def pairwise(y, preds):
    names = list(preds)
    return {f"{a} | {b}": mcnemar_test(y, preds[a], preds[b])
            for i, a in enumerate(names) for b in names[i + 1:]}


def main():
    ensure_dirs()
    log_environment("reviewer_checks")
    out = {}

    # DS2OS
    df = load_ds2os()
    y = ds2os_target(df)
    X = ds2os_features(df)
    X_tr, X_te, y_tr, y_te, _ = ds2os_split(X, y)
    preds, cost = fit_predict(X_tr, y_tr, X_te)
    out["ds2os"] = {
        "majority": majority(y_te),
        "accuracy_ci": {k: wilson(int((v == y_te).sum()), len(y_te)) for k, v in preds.items()},
        "mcnemar": pairwise(y_te, preds),
        "disagreements": {f"{a} | {b}": int((preds[a] != preds[b]).sum())
                          for i, a in enumerate(preds) for b in list(preds)[i + 1:]},
        "distinct_feature_combinations": int(X.drop_duplicates().shape[0]),
        "predict_us_per_sample": cost,
    }

    # Cross-fitted leakage score
    idx = np.arange(len(df))
    i_tr, i_te = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    p_maj = max(y[i_te].mean(), 1 - y[i_te].mean())
    rows = []
    for f in [c for c in df.columns if c != DS2OS_TARGET]:
        vals = df[f].astype(object).where(df[f].notna(), "nan").astype(str).to_numpy()
        lut = pd.crosstab(vals[i_tr], y[i_tr]).idxmax(axis=1).to_dict()
        pred = np.array([lut.get(v, 0) for v in vals[i_te]])
        L = float((pred == y[i_te]).mean())
        rows.append({"feature": f, "L_heldout": round(L, 4),
                     "L_star_heldout": round((L - p_maj) / (1 - p_maj), 3),
                     "test_values_unseen_in_train": int(sum(v not in lut for v in vals[i_te]))})
    out["ds2os"]["cross_fitted_leakage"] = rows

    # NSL-KDD holdout
    train, test = load_nsl()
    Xn_tr, Xn_te, yn_tr, yn_te = nsl_encode(train, test)
    Xs_tr, Xs_te = scale(Xn_tr, Xn_te)
    npreds, ncost = fit_predict(Xs_tr, yn_tr, Xs_te)
    seen = set(train["label"]) - {"normal"}
    lab = test["label"].to_numpy()
    is_norm = lab == "normal"
    is_seen = np.isin(lab, list(seen))
    is_novel = ~is_norm & ~is_seen

    # Random split of KDDTrain+ (Table 5 protocol)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        Xn_tr, yn_tr, test_size=0.3, random_state=SEED, stratify=yn_tr)
    Xr_tr, Xr_te = scale(Xr_tr, Xr_te)
    rpreds, _ = fit_predict(Xr_tr, yr_tr, Xr_te)

    out["nsl_kdd"] = {
        "majority": majority(yn_te),
        "accuracy_ci": {k: wilson(int((v == yn_te).sum()), len(yn_te)) for k, v in npreds.items()},
        "mcnemar": pairwise(yn_te, npreds),
        "holdout_counts": {"normal": int(is_norm.sum()), "seen_attack": int(is_seen.sum()),
                           "novel_attack": int(is_novel.sum())},
        "decomposition": {k: {
            "specificity_holdout": float((v[is_norm] == 0).mean()),
            "recall_seen_holdout": float((v[is_seen] == 1).mean()),
            "recall_novel_holdout": float((v[is_novel] == 1).mean()),
            "specificity_random": float((rpreds[k][yr_te == 0] == 0).mean()),
            "recall_random": float((rpreds[k][yr_te == 1] == 1).mean()),
        } for k, v in npreds.items()},
        "predict_us_per_sample": ncost,
    }

    path = METRICS / "reviewer_checks.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
