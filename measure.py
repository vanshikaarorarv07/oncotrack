# measure.py
# Phase 6: count and measure the tumours.
#
# For every TEST scan (and every VALIDATION scan, which compare.py needs to
# learn its rule) we take the cleaned tumour mask (from false_alarm_check.py),
# then:
#   1. COUNT:    every separate blob = one tumour
#   2. LOCATE:   where is it? (left/right, front/back, upper/lower)
#   3. MEASURE:  voxels -> cm3, using the scan's real voxel size
#   4. CORRECT:  the U-Net draws tumours too small, so we multiply our volumes by a
#                correction factor learned on the VALIDATION scans (like fixing a
#                scale that always shows half your weight). Never learned on test.
#   5. COMPARE:  our volume vs the expert's volume -> volume error in %
#
# Before all that (model mode only): REMOVE TINY BLOBS. The U-Net leaves many tiny
# spots (a few voxels) that are not tumours, so we counted 13 tumours where the expert
# counted 1. We try a few minimum sizes on the VALIDATION scans and keep the one where
# our count is closest to the expert's count. The final masks are saved in
# outputs/final_masks/ (compare.py and the dashboard read them).
#
# Run:  python measure.py           (uses the cleaned masks from the U-Net)
#       python measure.py expert    (CHECK: uses the expert's own slice masks,
#                                    to see how much error the slicing adds)

import os
import sys
import glob
import numpy as np
import pandas as pd
import nibabel as nib
from PIL import Image
from skimage.measure import label, regionprops

RAW_FOLDER = "data/raw"
SLICES_FOLDER = "data/slices"
CLEAN_FOLDER = "outputs/cleaned_masks"
FINAL_FOLDER = "outputs/final_masks"
MIN_SIZES_MM3 = [0, 5, 10, 20, 40, 80]   # minimum tumour sizes we try (1 mm3 = 0.001 cm3)
MEASURABLE_MM = 10        # RANO-BM rule: a brain metastasis is "measurable" if it is at least 10 mm across
RESULTS_FOLDER = "results"
SLICE_SIZE = 256          # make_slices.py made every slice 256 x 256

mode = "model"
if len(sys.argv) > 1 and sys.argv[1] == "expert":
    mode = "expert"
print("Mode:", mode)


def load_picture(path):
    return np.array(Image.open(path), dtype=np.float32) / 255.0


# --- Step 1: the real size of ONE voxel in our 256 x 256 slices ---
def slice_voxel_mm3(raw_file):
    # zooms = size of one voxel in the ORIGINAL scan, in mm (e.g. 0.49, 0.49, 1.0)
    zooms = raw_file.header.get_zooms()[:3]
    shape = raw_file.shape[:3]
    # make_slices.py squeezed each slice from e.g. 512 pixels to 256,
    # so each new pixel is 512/256 = 2 times wider. The slice thickness stays the same.
    width = zooms[0] * shape[0] / SLICE_SIZE
    height = zooms[1] * shape[1] / SLICE_SIZE
    thickness = zooms[2]
    return width * height * thickness


# --- Step 2: where is a tumour? ---
def location(centre, n_slices):
    z, row, col = centre
    # In our slices (after rot90): bigger column = patient's right,
    # top rows = front of the head, bigger slice number = higher up.
    side = "right" if col > SLICE_SIZE / 2 else "left"
    front_back = "front" if row < SLICE_SIZE / 2 else "back"
    up_down = "upper" if z > n_slices / 2 else "lower"
    return side + ", " + front_back + ", " + up_down


# --- Step 2b: how wide is a tumour? (for the doctors' RANO-BM counting rule) ---
def longest_diameter_mm(region_image, slice_axis, pixel_mm):
    # Longest straight line across the tumour on any one axial slice, in mm.
    # Doctors measure metastases this way; RANO-BM only COUNTS tumours of 10 mm or more
    # as "measurable". Smaller spots are listed apart: hard to judge, also for doctors.
    longest = 0.0
    for k in range(region_image.shape[slice_axis]):
        piece = np.take(region_image, k, axis=slice_axis)
        if piece.any():
            longest = max(longest, regionprops(piece.astype(np.uint8))[0].feret_diameter_max)
    return longest * pixel_mm


# --- Step 3: go through every scan of one split (test or val) ---
def scans_of(split):
    paths = sorted(glob.glob(os.path.join(SLICES_FOLDER, split, "images", "*.png")))
    scans = {}
    for path in paths:
        scan_id = os.path.basename(path).rsplit("_", 1)[0]
        if scan_id not in scans:
            scans[scan_id] = []
        scans[scan_id].append(path)
    return scans


def measure_split(split, min_mm3=0):
    scans = scans_of(split)
    scan_rows = []
    tumour_rows = []

    for scan_id in sorted(scans):
        # Our tumour mask, as a 3D block (slices, 256, 256)
        if mode == "expert":
            ours = np.stack([load_picture(p.replace("images", "masks")) for p in scans[scan_id]]) > 0.5
        else:
            clean_path = os.path.join(CLEAN_FOLDER, scan_id + ".npy")
            if not os.path.exists(clean_path):
                print("No cleaned mask for", scan_id, "- run false_alarm_check.py first")
                sys.exit()
            ours = np.load(clean_path)

        # The expert's answer, from the ORIGINAL full-size mask (the most exact)
        raw_seg = nib.as_closest_canonical(nib.load(os.path.join(RAW_FOLDER, scan_id + "-seg.nii.gz")))
        seg = np.asarray(raw_seg.dataobj)
        expert = (seg == 1) | (seg == 3)
        expert_voxel_mm3 = np.prod(raw_seg.header.get_zooms()[:3])
        expert_cm3 = expert.sum() * expert_voxel_mm3 / 1000      # 1 cm3 = 1000 mm3
        expert_map = label(expert)
        expert_count = expert_map.max()
        # The expert's measurable tumours (slices of the raw scan are along its 3rd axis)
        raw_zooms = raw_seg.header.get_zooms()[:3]
        raw_pixel_mm = (raw_zooms[0] + raw_zooms[1]) / 2
        expert_measurable = sum(longest_diameter_mm(r.image, 2, raw_pixel_mm) >= MEASURABLE_MM
                                for r in regionprops(expert_map))

        # Our volume: voxels x size of one voxel
        voxel_mm3 = slice_voxel_mm3(raw_seg)
        if mode == "model":
            ours = remove_small(ours, voxel_mm3, min_mm3)
            os.makedirs(FINAL_FOLDER, exist_ok=True)
            np.save(os.path.join(FINAL_FOLDER, scan_id + ".npy"), ours)
        our_cm3 = ours.sum() * voxel_mm3 / 1000

        # Count and describe each of our tumours
        # Our slices are 256 x 256, so one pixel = scan width / 256 (rows and columns are about the same)
        pixel_mm = (raw_zooms[0] * raw_seg.shape[0] + raw_zooms[1] * raw_seg.shape[1]) / 2 / SLICE_SIZE
        tumour_map = label(ours)
        our_measurable = 0
        for region in regionprops(tumour_map):
            diameter = longest_diameter_mm(region.image, 0, pixel_mm)
            our_measurable += diameter >= MEASURABLE_MM
            tumour_rows.append({
                "scan": scan_id,
                "tumour": region.label,
                "volume_cm3": round(region.area * voxel_mm3 / 1000, 3),
                "diameter_mm": round(diameter, 1),
                "measurable": bool(diameter >= MEASURABLE_MM),
                "location": location(region.centroid, ours.shape[0]),
                "slice": scans[scan_id][int(region.centroid[0])].rsplit("_", 1)[1][:-4],
            })

        # Volume error in %, only if the expert sees a tumour (can't divide by 0)
        if expert_cm3 > 0:
            error = abs(our_cm3 - expert_cm3) / expert_cm3 * 100
        else:
            error = float("nan")

        scan_rows.append({
            "scan": scan_id,
            "our_count": tumour_map.max(),
            "expert_count": expert_count,
            "our_measurable": int(our_measurable),
            "expert_measurable": int(expert_measurable),
            "our_cm3": round(our_cm3, 3),
            "expert_cm3": round(expert_cm3, 3),
            "error_pct": round(error, 1),
        })

    scan_table = pd.DataFrame(scan_rows)
    tumour_table = pd.DataFrame(tumour_rows, columns=["scan", "tumour", "volume_cm3", "diameter_mm",
                                                      "measurable", "location", "slice"])
    return scan_table, tumour_table


# --- Step 3b: remove tiny blobs, and choose the minimum size on VALIDATION scans ---
def remove_small(mask, voxel_mm3, min_mm3):
    # Keep only blobs that are at least min_mm3 big
    if min_mm3 <= 0:
        return mask
    blob_map = label(mask)
    sizes = np.bincount(blob_map.ravel()) * voxel_mm3     # size of every blob in mm3
    big = np.nonzero(sizes >= min_mm3)[0]
    big = big[big > 0]                                   # 0 is the background
    return np.isin(blob_map, big)


def choose_min_size():
    # For every validation scan: sizes of our blobs + the expert's count.
    # Then for each minimum size: how far is our count from the expert's? (median over scans)
    scans = scans_of("val")
    data = []
    for scan_id in sorted(scans):
        ours = np.load(os.path.join(CLEAN_FOLDER, scan_id + ".npy"))
        raw_seg = nib.as_closest_canonical(nib.load(os.path.join(RAW_FOLDER, scan_id + "-seg.nii.gz")))
        seg = np.asarray(raw_seg.dataobj)
        expert_count = label((seg == 1) | (seg == 3)).max()
        blob_sizes = np.bincount(label(ours).ravel())[1:] * slice_voxel_mm3(raw_seg)
        data.append((expert_count, blob_sizes))
    rows = []
    for min_mm3 in MIN_SIZES_MM3:
        gaps = [abs(int((sizes >= min_mm3).sum()) - expert) for expert, sizes in data]
        rows.append({"min_mm3": min_mm3, "median_count_gap": float(np.median(gaps)),
                     "mean_count_gap": round(float(np.mean(gaps)), 2)})
    table = pd.DataFrame(rows)
    print("Count gap to the expert on", len(data), "validation scans, for each minimum size:")
    print(table.to_string(index=False))
    # Best = smallest median gap; if two sizes tie, the smaller size (removes fewer real tumours)
    best = table.sort_values(["median_count_gap", "mean_count_gap", "min_mm3"]).iloc[0]
    return float(best["min_mm3"]), table


# --- Step 4: correction factor, learned on the VALIDATION scans ---
def correction_factor(table):
    # For each validation scan: how many times bigger is the expert's volume than ours?
    # The median of that is our factor (median: one strange scan can't pull it far).
    both = table[(table["our_cm3"] > 0) & (table["expert_cm3"] > 0)]
    if mode == "expert" or len(both) == 0:
        return 1.0                     # CHECK mode: the expert masks need no correction
    return float((both["expert_cm3"] / both["our_cm3"]).median())


def apply_factor(table, factor):
    table["raw_cm3"] = table["our_cm3"]                     # keep the uncorrected volume too
    table["our_cm3"] = (table["raw_cm3"] * factor).round(3)
    has_expert = table["expert_cm3"] > 0
    table["error_pct"] = float("nan")
    table.loc[has_expert, "error_pct"] = (
        (table["our_cm3"] - table["expert_cm3"]).abs() / table["expert_cm3"] * 100).round(1)
    return table


# --- Step 5: measure val first (to learn the factor), then test (the results) ---
min_mm3 = 0
if mode == "model":
    min_mm3, size_table = choose_min_size()
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    size_table.to_csv(os.path.join(RESULTS_FOLDER, "min_size_choice.csv"), index=False)
    print("Chosen minimum tumour size:", min_mm3, "mm3 (=", min_mm3 / 1000, "cm3, before the correction factor)")
    print()
val_table, _ = measure_split("val", min_mm3)
scan_table, tumour_table = measure_split("test", min_mm3)

raw_errors = scan_table["error_pct"].dropna()      # before correction, for the README
factor = correction_factor(val_table)
val_table = apply_factor(val_table, factor)
scan_table = apply_factor(scan_table, factor)
tumour_table["volume_cm3"] = (tumour_table["volume_cm3"] * factor).round(3)
# Widths are corrected too: volume x factor means width x cube root of factor (a 3D shape)
tumour_table["diameter_mm"] = (tumour_table["diameter_mm"] * factor ** (1 / 3)).round(1)
tumour_table["measurable"] = tumour_table["diameter_mm"] >= MEASURABLE_MM
counts = tumour_table.groupby("scan")["measurable"].sum()
scan_table["our_measurable"] = scan_table["scan"].map(counts).fillna(0).astype(int)

for _, row in scan_table.iterrows():
    print(row["scan"], "| tumours", row["our_count"], "(expert", str(row["expert_count"]) + ")",
          "| volume", round(row["our_cm3"], 2), "cm3 (expert", round(row["expert_cm3"], 2),
          ") | error", row["error_pct"], "%")

errors = scan_table["error_pct"].dropna()
typical_error = errors.median()
all_gap = (scan_table["our_count"] - scan_table["expert_count"]).abs()
measurable_gap = (scan_table["our_measurable"] - scan_table["expert_measurable"]).abs()      # median: one strange scan can't pull it far

print()
print("=== VOLUME RESULTS (" + mode + ") ===")
print("Correction factor (learned on validation scans):", round(factor, 2))
print("Test scans:", len(scan_table), "| with expert tumour:", len(errors))
print("Typical volume error (median): before correction", round(raw_errors.median(), 1),
      "% -> after", round(typical_error, 1), "%")
print("Middle half of scans between:", round(errors.quantile(0.25), 1), "% and",
      round(errors.quantile(0.75), 1), "%")
print("Tumour COUNT gap to the expert (median over test scans): all tumours", all_gap.median(),
      "| measurable tumours (>= " + str(MEASURABLE_MM) + " mm, RANO-BM)", measurable_gap.median())
print("Scans with exactly the expert's count: all tumours", int((all_gap == 0).sum()), "of", len(scan_table),
      "| measurable", int((measurable_gap == 0).sum()), "of", len(scan_table))

# Save. Test tables are the results (the dashboard reads them);
# volumes_<mode>_val.csv is only used by compare.py to learn its rule.
os.makedirs(RESULTS_FOLDER, exist_ok=True)
scan_table.to_csv(os.path.join(RESULTS_FOLDER, "volumes_" + mode + ".csv"), index=False)
val_table.to_csv(os.path.join(RESULTS_FOLDER, "volumes_" + mode + "_val.csv"), index=False)
tumour_table.to_csv(os.path.join(RESULTS_FOLDER, "tumours_" + mode + ".csv"), index=False)
pd.DataFrame([{"mode": mode, "typical_error_pct": round(typical_error, 1),
               "raw_error_pct": round(raw_errors.median(), 1),
               "correction_factor": round(factor, 3), "min_mm3": min_mm3, "scans": len(errors)}]).to_csv(
    os.path.join(RESULTS_FOLDER, "volume_summary_" + mode + ".csv"), index=False)
print("Tables saved in", RESULTS_FOLDER)
