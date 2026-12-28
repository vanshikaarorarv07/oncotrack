# false_alarm_check.py
# Phase 5: the ML false alarm checker.
#
# The U-Net colours in "blobs" (groups of touching tumour pixels).
# Some blobs are real tumours, some are false alarms.
# For every blob we measure a few numbers (features), then a machine learning
# model learns to say "real tumour" (1) or "false alarm" (0).
#
# Right answers come from the expert masks:
#   blob touches the expert tumour -> real (1), otherwise -> false alarm (0)
#
# Plan: learn on VALIDATION patients, check on TEST patients
# (the U-Net never trained on either, so its mistakes there are honest).
#
# Before that, we pick the CUT-OFF: the U-Net gives every pixel a number 0..1,
# and above the cut-off we call it tumour. 0.5 drew tumours too small (first run:
# volumes 63% too low), so we try a few cut-offs on the VALIDATION patients and
# keep the one with the best Dice. Never on test patients: that would be cheating.

import os
import sys
import glob
import numpy as np
import pandas as pd
import joblib
from PIL import Image
from skimage.measure import label, regionprops
from tensorflow import keras
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score, cross_val_predict
from xgboost import XGBClassifier

SLICES_FOLDER = "data/slices"
MODEL_FOLDER = "models"
RESULTS_FOLDER = "results"
CLEAN_FOLDER = "outputs/cleaned_masks"
CONFIDENCE_FOLDER = "outputs/confidence"     # saved U-Net outputs, so we only predict once
CUTOFFS = [0.1, 0.2, 0.3, 0.4, 0.5]          # cut-offs we try on the validation patients

from slice_stack import model_input   # 1 slice (v1, v2) or 3 slices (v3) per prediction
from blob_features import FEATURES, blob_features   # the numbers we measure per blob (9 features)


# --- Step 1: load the trained U-Net ---
model_path = os.path.join(MODEL_FOLDER, "best_model.keras")
if not os.path.exists(model_path):
    model_path = os.path.join(MODEL_FOLDER, "last_model.keras")
print("Using U-Net:", model_path)
unet = keras.models.load_model(model_path, compile=False)


def load_picture(path):
    return np.array(Image.open(path), dtype=np.float32) / 255.0


def group_by_scan(split):
    # Same as test.py: BMETS0001_02_116.png -> scan "BMETS0001_02"
    paths = sorted(glob.glob(os.path.join(SLICES_FOLDER, split, "images", "*.png")))
    scans = {}
    for path in paths:
        scan_id = os.path.basename(path).rsplit("_", 1)[0]
        if scan_id not in scans:
            scans[scan_id] = []
        scans[scan_id].append(path)
    return scans


def confidence_for_scan(scan_id, paths):
    # confidence = the U-Net's number between 0 and 1 for every pixel.
    # Predicting is slow on a laptop, so we save it the first time (as 0..255
    # to keep the file small) and just load it the next time.
    saved = os.path.join(CONFIDENCE_FOLDER, scan_id + ".npy")
    if not os.path.exists(saved):
        images = np.stack([load_picture(p) for p in paths])
        confidence = unet.predict(model_input(images, unet.input_shape[-1]), batch_size=8, verbose=0)[..., 0]
        os.makedirs(CONFIDENCE_FOLDER, exist_ok=True)
        np.save(saved, np.round(confidence * 255).astype(np.uint8))
    return np.load(saved).astype(np.float32) / 255


def expert_masks(paths):
    return np.stack([load_picture(p.replace("images", "masks")) for p in paths]) > 0.5


# --- Step 2: choose the cut-off on the VALIDATION patients ---
def choose_cutoff(split):
    scans = group_by_scan(split)
    overlap = {c: 0 for c in CUTOFFS}
    total = {c: 0 for c in CUTOFFS}
    for scan_id in sorted(scans):
        confidence = confidence_for_scan(scan_id, scans[scan_id])
        experts = expert_masks(scans[scan_id])
        for c in CUTOFFS:
            predicted = confidence > c
            overlap[c] += (predicted & experts).sum()
            total[c] += predicted.sum() + experts.sum()
        print("  ", scan_id, "done")
    table = pd.DataFrame({"cutoff": CUTOFFS,
                          "val_dice": [round(2 * overlap[c] / total[c], 4) for c in CUTOFFS]})
    print(table.to_string(index=False))
    best = float(table.loc[table["val_dice"].idxmax(), "cutoff"])
    return best, table


# --- Step 3: find every blob and measure its features ---
def blobs_for_scan(scan_id, paths):
    images = np.stack([load_picture(p) for p in paths])
    experts = expert_masks(paths)
    confidence = confidence_for_scan(scan_id, paths)
    predicted = confidence > THRESHOLD

    # label() gives every separate blob its own number (1, 2, 3, ...)
    blob_map = label(predicted)
    table = blob_features(images, confidence, blob_map)      # blob_features.py
    table.insert(0, "scan", scan_id)
    table.insert(1, "patient", scan_id.split("_")[0])
    # Right answer from the expert: does the blob touch the expert's tumour?
    table["real"] = [int(experts[tuple(r.coords.T)].any()) for r in regionprops(blob_map)]
    return table.to_dict("records"), blob_map, experts


def blobs_for_split(split):
    scans = group_by_scan(split)
    all_rows = []
    blob_maps = {}
    for scan_id in sorted(scans):
        rows, blob_map, experts = blobs_for_scan(scan_id, scans[scan_id])
        all_rows = all_rows + rows
        blob_maps[scan_id] = (blob_map, experts)
        print("  ", scan_id, "->", len(rows), "blobs")
    return pd.DataFrame(all_rows, columns=["scan", "patient", "blob"] + FEATURES + ["real"]), blob_maps


# --- Step 4: blobs for learning (validation) and for checking (test) ---
learn_split = "val"
if len(group_by_scan("val")) == 0:
    # Not ideal: the U-Net already saw training patients, so its mistakes there
    # are easier than on new patients. Only for testing the code.
    print("WARNING: no validation slices, learning from TRAIN patients instead")
    learn_split = "train"

os.makedirs(RESULTS_FOLDER, exist_ok=True)
print("Choosing the cut-off on", learn_split, "scans (Dice for each cut-off)...")
THRESHOLD, cutoff_table = choose_cutoff(learn_split)
cutoff_table.to_csv(os.path.join(RESULTS_FOLDER, "cutoff_choice.csv"), index=False)
print("Chosen cut-off:", THRESHOLD)
print()

print("Finding blobs in", learn_split, "scans...")
learn_blobs, learn_maps = blobs_for_split(learn_split)
print("Finding blobs in test scans...")
test_blobs, test_maps = blobs_for_split("test")

learn_blobs.to_csv(os.path.join(RESULTS_FOLDER, "blobs_learn.csv"), index=False)
test_blobs.to_csv(os.path.join(RESULTS_FOLDER, "blobs_test.csv"), index=False)

n_real = int(learn_blobs["real"].sum())
n_false = len(learn_blobs) - n_real
print()
print("Learning blobs:", len(learn_blobs), "| real:", n_real, "| false alarms:", n_false)
print("Test blobs:    ", len(test_blobs), "| real:", int(test_blobs["real"].sum()),
      "| false alarms:", len(test_blobs) - int(test_blobs["real"].sum()))

# We need examples of BOTH kinds to learn the difference
if n_real == 0 or n_false == 0:
    print()
    print("STOP: the U-Net gave no", "real tumours" if n_real == 0 else "false alarms",
          "to learn from. Train the U-Net properly first (Kaggle), then run this again.")
    sys.exit()


# --- Step 5: three models to compare ---
# Class imbalance: usually there are many more false alarms than real tumours.
# "balanced" / scale_pos_weight make a mistake on the rare kind count more.
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),     # puts all features on the same scale (voxels are big numbers, fill is 0-1)
        LogisticRegression(class_weight="balanced", max_iter=1000)),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1,
        scale_pos_weight=n_false / n_real, random_state=42),
}

X_learn = learn_blobs[FEATURES].values
y_learn = learn_blobs["real"].values
patients = learn_blobs["patient"].values

# Compare them fairly with cross-validation BY PATIENT: learn on some patients,
# score on the others, repeat. Needs at least 2 patients.
n_folds = min(3, len(np.unique(patients)))
if n_folds >= 2:
    print()
    print("Comparing models (", n_folds, "-fold cross-validation by patient, balanced accuracy):")
    best_name, best_score = None, -1
    for name in models:
        scores = cross_val_score(models[name], X_learn, y_learn, groups=patients,
                                 cv=GroupKFold(n_splits=n_folds), scoring="balanced_accuracy")
        print("  ", name, round(scores.mean(), 3))
        if scores.mean() > best_score:
            best_name, best_score = name, scores.mean()
else:
    print()
    print("Only 1 patient to learn from: cannot compare models fairly, using XGBoost (the plan's choice)")
    best_name = "XGBoost"
print("Chosen model:", best_name)

# Clean the VALIDATION scans too (compare.py needs them to learn its rule).
# Fair way: each validation patient is cleaned by a model that did NOT learn
# from that patient (cross_val_predict does exactly that, fold by fold).
if n_folds >= 2:
    learn_blobs["keep"] = cross_val_predict(models[best_name], X_learn, y_learn, groups=patients,
                                            cv=GroupKFold(n_splits=n_folds))
else:
    learn_blobs["keep"] = 1

checker = models[best_name]
checker.fit(X_learn, y_learn)
joblib.dump(checker, os.path.join(MODEL_FOLDER, "false_alarm_model.pkl"))

# Which feature did it rely on most?
if best_name == "Logistic Regression":
    importance = np.abs(checker[-1].coef_[0])     # size of each weight
else:
    importance = checker.feature_importances_
importance_table = pd.DataFrame({"feature": FEATURES, "importance": importance})
importance_table = importance_table.sort_values("importance", ascending=False)
importance_table.to_csv(os.path.join(RESULTS_FOLDER, "feature_importance.csv"), index=False)
print()
print("Feature importance:")
print(importance_table.to_string(index=False))


# --- Step 6: check on TEST patients ---
if len(test_blobs) == 0:
    print()
    print("No blobs in the test scans, nothing to clean.")
    sys.exit()

test_blobs["keep"] = checker.predict(test_blobs[FEATURES].values)

real = test_blobs[test_blobs["real"] == 1]
false = test_blobs[test_blobs["real"] == 0]
print()
print("=== FALSE ALARM CHECKER ON TEST PATIENTS ===")
if len(false) > 0:
    removed = 100 * (false["keep"] == 0).sum() / len(false)
    print("False alarms removed:", round(removed, 1), "%  (", int((false["keep"] == 0).sum()), "of", len(false), ")")
else:
    print("False alarms removed: no false alarms in test")
if len(real) > 0:
    kept = 100 * (real["keep"] == 1).sum() / len(real)
    print("Real tumours kept:   ", round(kept, 1), "%  (", int((real["keep"] == 1).sum()), "of", len(real), ")")
else:
    print("Real tumours kept: no real tumours in test")
test_blobs.to_csv(os.path.join(RESULTS_FOLDER, "blobs_test.csv"), index=False)


# --- Step 7: build the cleaned masks (only the kept blobs) and Dice before/after ---
def dice(predicted, expert):
    total = predicted.sum() + expert.sum()
    return 2 * (predicted & expert).sum() / total if total > 0 else float("nan")


def save_cleaned(maps, blobs, show):
    # Returns the overall Dice before and after cleaning (all scans together)
    os.makedirs(CLEAN_FOLDER, exist_ok=True)
    sums = {"before": [0, 0], "after": [0, 0]}     # [overlap, total]
    for scan_id in sorted(maps):
        blob_map, experts = maps[scan_id]
        kept_blobs = blobs[(blobs["scan"] == scan_id) & (blobs["keep"] == 1)]["blob"].values
        before = blob_map > 0
        after = np.isin(blob_map, kept_blobs)
        np.save(os.path.join(CLEAN_FOLDER, scan_id + ".npy"), after)   # used by measure.py
        for name, mask in [("before", before), ("after", after)]:
            sums[name][0] += 2 * (mask & experts).sum()
            sums[name][1] += mask.sum() + experts.sum()
        if show:
            print(scan_id, "| Dice before", round(dice(before, experts), 3),
                  "| after", round(dice(after, experts), 3))
    return sums["before"][0] / sums["before"][1], sums["after"][0] / sums["after"][1]


save_cleaned(learn_maps, learn_blobs, show=False)
dice_before, dice_after = save_cleaned(test_maps, test_blobs, show=True)
print()
print("OVERALL TEST DICE at cut-off", THRESHOLD, "| before cleaning:", round(dice_before, 3),
      "| after cleaning:", round(dice_after, 3))
pd.DataFrame([{"cutoff": THRESHOLD, "test_dice_before": round(dice_before, 3),
               "test_dice_after": round(dice_after, 3)}]).to_csv(
    os.path.join(RESULTS_FOLDER, "cleaning_summary.csv"), index=False)
print("Cleaned masks saved in", CLEAN_FOLDER, "(validation and test scans)")
