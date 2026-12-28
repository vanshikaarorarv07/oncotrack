# compare.py
# Phase 7: compare each patient's scans over time.
#
# For every pair of scans in date order (scan 1 -> 2, 2 -> 3, ...):
#   1. Volume change in %
#   2. Call it GREW / SHRANK only if the change is bigger than the mistake we
#      usually make on a CHANGE, otherwise UNCLEAR (it could just be our mistake).
#      That usual mistake is measured on the VALIDATION patients, never on test.
#   3. Special cases: NEW (no tumour before), GONE (no tumour now),
#      NONE (no tumour in either), and a normal first scan (no % possible)
#   4. Match single tumours between the two dates: which are new, which are gone
#   5. Check: do we make the same call as the expert masks? (change agreement)
#
# Run:  python compare.py          (our cleaned masks + our volume error)
#       python compare.py expert   (CHECK: expert slice masks, to test the code)

import os
import sys
import glob
import numpy as np
import pandas as pd
from PIL import Image
from skimage.measure import label, regionprops
from scipy.ndimage import binary_dilation

TEST_FOLDER = "data/slices/test"
CLEAN_FOLDER = "outputs/final_masks"   # measure.py: cleaned masks without tiny blobs
RESULTS_FOLDER = "results"
CLINICAL_FILE = "data/clinical.tsv"

mode = "model"
if len(sys.argv) > 1 and sys.argv[1] == "expert":
    mode = "expert"
print("Mode:", mode)


# --- Step 1: read the volumes from measure.py ---
volumes = pd.read_csv(os.path.join(RESULTS_FOLDER, "volumes_" + mode + ".csv"))
val_volumes = pd.read_csv(os.path.join(RESULTS_FOLDER, "volumes_" + mode + "_val.csv"))


def percent_change(before_cm3, after_cm3):
    # nan when there was no tumour before (a % change from 0 is impossible)
    if before_cm3 == 0:
        return float("nan")
    return (after_cm3 - before_cm3) / before_cm3 * 100


# --- Step 1b: learn the rule on the VALIDATION patients ---
# First try (kept for the README): "2 x our volume error" = 127 %, so almost
# everything was UNCLEAR. But the U-Net draws tumours too small on BOTH scans
# in a similar way, so the change it measures is much better than its volumes.
# So now we measure the mistake on the change itself:
#   for every validation scan pair: how far is our change % from the expert's?
# The typical (median) gap is our rule: a change must be bigger than that.
val_volumes["patient"] = val_volumes["scan"].str.split("_").str[0]
gaps = []
for patient, scans in val_volumes.groupby("patient"):
    scans = scans.sort_values("scan")
    for i in range(len(scans) - 1):
        a, b = scans.iloc[i], scans.iloc[i + 1]
        ours = percent_change(a["our_cm3"], b["our_cm3"])
        expert = percent_change(a["expert_cm3"], b["expert_cm3"])
        if not (np.isnan(ours) or np.isnan(expert)):
            gaps.append(abs(ours - expert))
threshold = round(float(np.median(gaps)), 1)
print("Validation scan pairs used:", len(gaps))
print("Typical mistake on a change (median gap to the expert):", threshold,
      "% -> a change must be bigger than", threshold, "%")
if mode == "expert":
    print("(CHECK mode: this mistake is tiny, so almost every change counts as real)")
os.makedirs(RESULTS_FOLDER, exist_ok=True)
pd.DataFrame([{"mode": mode, "threshold_pct": threshold, "val_pairs": len(gaps)}]).to_csv(
    os.path.join(RESULTS_FOLDER, "change_rule_" + mode + ".csv"), index=False)


# --- Step 2: when was each scan made? (from the clinical table) ---
clinical = pd.read_csv(CLINICAL_FILE, sep="\t", encoding="latin-1")
clinical.columns = [c.strip() for c in clinical.columns]
age_columns = ["Age at Imaging (first MRI after diagnosis)",
               "Age at Imaging (second MRI after diagnosis)",
               "Age at Imaging (third MRI after diagnosis)",
               "Age at Imaging (fourth MRI after diagnosis)"]


def scan_ages(patient):
    # Returns the age (in years) at each scan, in scan order, and whether
    # scan _01 is a normal scan from BEFORE the cancer was found.
    row = clinical[clinical["Case ID"] == patient].iloc[0]
    normal_first = row["MRI without metastases"] == "Yes"
    ages = []
    if normal_first:
        ages.append(row["Age at imaging (MRI without metastases)"])
    for column in age_columns:
        if not pd.isna(row[column]):
            ages.append(row[column])
    return ages, normal_first


# --- Step 3: load a scan's tumour mask as a 3D block ---
def load_mask(scan_id):
    paths = sorted(glob.glob(os.path.join(TEST_FOLDER, "masks", scan_id + "_*.png")))
    if mode == "expert":
        return np.stack([np.array(Image.open(p)) > 127 for p in paths])
    return np.load(os.path.join(CLEAN_FOLDER, scan_id + ".npy"))


def slice_numbers(scan_id):
    paths = sorted(glob.glob(os.path.join(TEST_FOLDER, "masks", scan_id + "_*.png")))
    return [int(os.path.basename(p).rsplit("_", 1)[1][:-4]) for p in paths]


def full_mask(scan_id, n_slices):
    # Put every saved slice back at its own slice number, so two scans of
    # the same patient line up slice by slice (they were aligned by the dataset makers).
    mask = load_mask(scan_id)
    full = np.zeros((n_slices, mask.shape[1], mask.shape[2]), dtype=bool)
    for k, number in enumerate(slice_numbers(scan_id)):
        full[number] = mask[k]
    return full


# --- Step 4: match single tumours between two dates ---
def has_partner(tumour_box, other_box):
    # Does this tumour touch anything in the other scan?
    # We allow a 2-voxel gap, because a tumour can move a little or shrink.
    grown = binary_dilation(tumour_box, iterations=2)
    return np.any(other_box[grown])


def count_unmatched(this_map, other_mask):
    unmatched = 0
    for region in regionprops(this_map):
        # Only look at a small box around the tumour (much faster than the whole brain)
        z0, y0, x0, z1, y1, x1 = region.bbox
        z0, y0, x0 = max(z0 - 3, 0), max(y0 - 3, 0), max(x0 - 3, 0)
        box = (slice(z0, z1 + 3), slice(y0, y1 + 3), slice(x0, x1 + 3))
        if not has_partner(this_map[box] == region.label, other_mask[box]):
            unmatched = unmatched + 1
    return unmatched


def match_tumours(before, after):
    new = count_unmatched(label(after), before)    # in the new scan, nothing there before
    gone = count_unmatched(label(before), after)   # in the old scan, nothing there now
    return new, gone


# --- Step 5: grew / shrank / unclear ---
def call_change(before_cm3, after_cm3):
    if before_cm3 == 0 and after_cm3 == 0:
        return "none", float("nan")
    if before_cm3 == 0:
        return "new", float("nan")        # % change from 0 is impossible
    if after_cm3 == 0:
        return "gone", -100.0
    change = percent_change(before_cm3, after_cm3)
    if change > threshold:
        return "grew", change
    if change < -threshold:
        return "shrank", change
    return "unclear", change


# --- Step 6: go through every test patient, scan pair by scan pair ---
volumes["patient"] = volumes["scan"].str.split("_").str[0]
rows = []
for patient in sorted(volumes["patient"].unique()):
    scans = volumes[volumes["patient"] == patient].sort_values("scan")   # _01, _02, ... = date order
    ages, normal_first = scan_ages(patient)
    scan_list = scans["scan"].tolist()
    if len(ages) != len(scan_list):
        print("WARNING:", patient, "has", len(scan_list), "scans but", len(ages), "dates")

    # The deepest slice number in this patient's scans (all scans have the same size)
    n_slices = max(max(slice_numbers(s)) for s in scan_list) + 1

    print()
    print(patient + (" (first scan is a NORMAL scan from before diagnosis)" if normal_first else ""))
    for i in range(len(scan_list) - 1):
        a = scans.iloc[i]
        b = scans.iloc[i + 1]
        # Ages are rounded to 0.1 year (about 1.2 months), so months are rough
        # (0.0 means "less than about a month apart")
        months = (ages[i + 1] - ages[i]) * 12 if i + 1 < len(ages) else float("nan")

        our_call, our_change = call_change(a["our_cm3"], b["our_cm3"])
        expert_call, expert_change = call_change(a["expert_cm3"], b["expert_cm3"])
        new, gone = match_tumours(full_mask(a["scan"], n_slices), full_mask(b["scan"], n_slices))

        if i == 0 and normal_first:
            note = "normal first scan: no % change possible"
        else:
            note = ""

        rows.append({
            "patient": patient, "from_scan": a["scan"], "to_scan": b["scan"],
            "months": round(months, 1),
            "our_from_cm3": a["our_cm3"], "our_to_cm3": b["our_cm3"],
            "our_change_pct": round(our_change, 1), "our_call": our_call,
            "new_tumours": new, "gone_tumours": gone,
            "expert_from_cm3": a["expert_cm3"], "expert_to_cm3": b["expert_cm3"],
            "expert_change_pct": round(expert_change, 1), "expert_call": expert_call,
            "agree": our_call == expert_call, "note": note,
        })
        print("  ", a["scan"][-2:], "->", b["scan"][-2:], "|", round(months, 1), "months |",
              a["our_cm3"], "->", b["our_cm3"], "cm3 |", our_call.upper(),
              "(" + str(round(our_change, 1)) + "%)" if not np.isnan(our_change) else "",
              "| new", new, "gone", gone, "| expert says", expert_call.upper(), note)


# --- Step 7: summary and save ---
table = pd.DataFrame(rows)
agreement = 100 * table["agree"].mean()
print()
print("=== CHANGE RESULTS (" + mode + ") ===")
print("Scan pairs:", len(table))
print("Our calls:", table["our_call"].value_counts().to_dict())
print("Change agreement with the expert:", round(agreement, 1), "%")
table.to_csv(os.path.join(RESULTS_FOLDER, "changes_" + mode + ".csv"), index=False)
print("Saved to", os.path.join(RESULTS_FOLDER, "changes_" + mode + ".csv"))
