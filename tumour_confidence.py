# tumour_confidence.py
# Phase 8 (extra): how sure are we that each tumour is REAL?
#
# The false alarm checker gives every blob a score from 0 to 1. That score is too
# optimistic: when it says 0.55, only about 1 in 4 blobs is a real tumour.
# So we CALIBRATE it (like correcting a clock that always runs fast):
#   1. On the VALIDATION patients, score each blob with a checker that never saw
#      that patient (cross_val_predict, same idea as in false_alarm_check.py).
#   2. Learn a simple curve (logistic regression): score -> chance of being real.
#   3. Give every tumour in the dashboard its confidence.
#   4. CHECK it on the TEST patients. Nothing is learned from them.
#
# Run after false_alarm_check.py and measure.py:  python tumour_confidence.py

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

from skimage.measure import label

from blob_features import FEATURES

RESULTS_FOLDER = "results"
CHECKER_FILE = "models/false_alarm_model.pkl"
CONFIDENCE_FILE = "models/confidence_model.pkl"


def chance_real(blobs, checker, curve):
    # Score from the checker -> calibrated chance (0..1) that the blob is a real tumour
    score = checker.predict_proba(blobs[FEATURES].values)[:, 1]
    return curve.predict_proba(score.reshape(-1, 1))[:, 1]


if __name__ == "__main__":
    learn = pd.read_csv(os.path.join(RESULTS_FOLDER, "blobs_learn.csv"))
    test = pd.read_csv(os.path.join(RESULTS_FOLDER, "blobs_test.csv"))
    checker = joblib.load(CHECKER_FILE)

    # --- Steps 1 + 2: learn the curve on the validation patients ---
    folds = GroupKFold(n_splits=min(3, learn["patient"].nunique()))
    score = cross_val_predict(clone(checker), learn[FEATURES].values, learn["real"],
                              groups=learn["patient"], cv=folds, method="predict_proba")[:, 1]
    curve = LogisticRegression().fit(score.reshape(-1, 1), learn["real"])
    joblib.dump(curve, CONFIDENCE_FILE)

    test["confidence"] = chance_real(test, checker, curve)
    kept = test[test["keep"] == 1].copy()

    # --- Step 3: give every tumour in the dashboard its confidence ---
    # measure.py threw away the tiniest blobs and gave the rest new numbers (T1, T2, ...).
    # The two masks tell us which blob became which tumour: they cover the same pixels.
    tumours = pd.read_csv(os.path.join(RESULTS_FOLDER, "tumours_model.csv"))
    kept = kept.sort_values(["scan", "blob"])
    kept["order"] = kept.groupby("scan").cumcount() + 1       # blob number in the cleaned mask
    pairs = []
    for scan_id in sorted(tumours["scan"].unique()):
        blob_map = label(np.load("outputs/cleaned_masks/" + scan_id + ".npy"))
        tumour_map = label(np.load("outputs/final_masks/" + scan_id + ".npy"))
        numbers, first_pixel = np.unique(tumour_map, return_index=True)
        for tumour, pixel in zip(numbers[1:], first_pixel[1:]):       # [0] is the background
            pairs.append({"scan": scan_id, "tumour": tumour, "order": blob_map.ravel()[pixel]})
    kept = kept.merge(pd.DataFrame(pairs), on=["scan", "order"], validate="one_to_one")
    joined = tumours.merge(kept[["scan", "tumour", "voxels", "confidence", "real"]],
                           on=["scan", "tumour"], how="left", validate="one_to_one")
    # Safety check: every tumour has a blob, and volume must be blob size x one fixed number
    assert len(kept) == len(tumours) and joined["confidence"].notna().all(), "tumours and blobs do not match"
    for scan_id, rows in joined.groupby("scan"):
        size = rows["volume_cm3"].sum() / rows["voxels"].sum()
        assert np.allclose(rows["volume_cm3"], rows["voxels"] * size, rtol=0.01, atol=0.002), scan_id + ": wrong order"
    joined["confidence"] = joined["confidence"].round(3)
    joined[["scan", "tumour", "confidence"]].to_csv(
        os.path.join(RESULTS_FOLDER, "tumour_confidence.csv"), index=False)
    print("Saved the confidence of", len(joined), "tumours")

    # --- Step 4: check the confidence on the test patients (only tumours the dashboard shows) ---
    joined["group"] = pd.cut(joined["confidence"], [0, 0.35, 0.5, 1], right=False, labels=["low", "medium", "high"])
    check = joined.groupby("group", observed=False).agg(
        tumours=("real", "size"), we_said=("confidence", "mean"), really_real=("real", "mean")).round(3)
    print("Tumours on the test patients: what we said, and how many were really real")
    print(check.to_string())
    check.to_csv(os.path.join(RESULTS_FOLDER, "confidence_check.csv"))
