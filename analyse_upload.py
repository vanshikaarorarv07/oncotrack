# analyse_upload.py
# Phase 8 (extra): analyse ONE new MRI scan that someone uploads in the dashboard.
#
# It runs exactly the same steps as the study scans, using the same saved models:
#   1. Check the file: is it a 3D brain MRI we can trust our model on?
#   2. Cut it into 256 x 256 slices, the same way as make_slices.py
#   3. U-Net -> tumour confidence for every pixel (models/best_model.keras)
#   4. Same cut-off and same false alarm checker as false_alarm_check.py
#   5. Remove tiny blobs, then count, locate and measure each tumour, the same way as measure.py
#
# There is no expert mask for an uploaded scan, so nothing here can be checked.
# The app says so clearly: this is a model result, NOT a diagnosis.

import gzip
import hashlib
import os
import numpy as np
import pandas as pd
import nibabel as nib
import joblib
from skimage.transform import resize
from skimage.measure import label, regionprops

MODEL_FOLDER = "models"
RESULTS_FOLDER = "results"
SLICE_SIZE = 256          # same as make_slices.py
MIN_BRAIN_PIXELS = 1000   # same as make_slices.py
MEASURABLE_MM = 10       # RANO-BM: a metastasis is "measurable" from 10 mm across (as in measure.py)
from paths import ONLINE_FOLDER
from slice_stack import model_input
from tumour_confidence import chance_real
from blob_features import FEATURES, blob_features   # same blob numbers as false_alarm_check.py


class BadScan(Exception):
    # Raised when the file is not something our model should be used on
    pass


# --- Step 1: open and check the file ---
def open_scan(file_bytes, file_name):
    name = file_name.lower()
    if not (name.endswith(".nii") or name.endswith(".nii.gz")):
        raise BadScan("Please upload a NIfTI file (.nii or .nii.gz). Pictures (PNG/JPG) and DICOM folders "
                      "are not supported.")
    # Read it straight from memory: the scan is never written to disk
    try:
        data = gzip.decompress(file_bytes) if name.endswith(".gz") else file_bytes
        scan = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(data))
        volume = scan.get_fdata(dtype=np.float32, caching="unchanged")     # float32: half the memory
        zooms = [float(z) for z in scan.header.get_zooms()[:3]]
    except Exception:
        raise BadScan("This file could not be read as a NIfTI scan. It may be damaged.")

    warnings = []
    if volume.ndim == 4 and volume.shape[3] == 1:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise BadScan("This is not a single 3D scan (it has " + str(volume.ndim) + " dimensions).")
    if min(volume.shape) < 32 or max(volume.shape) > 1024:
        raise BadScan("The scan size " + str(volume.shape) + " is not a normal brain MRI size.")
    if not all(0.2 <= z <= 7 for z in zooms):
        raise BadScan("The voxel size " + str([round(z, 2) for z in zooms]) + " mm is not a normal MRI voxel size.")
    # CT scans store Hounsfield units: air is about -1000. MRI values are never strongly negative.
    if np.percentile(volume, 1) < -200:
        raise BadScan("This looks like a CT scan (it has strongly negative values, like air in Hounsfield units). "
                      "OncoTrack only learned from MRI with contrast (T1c), so it would give made-up results on CT.")
    if (volume > 0).sum() < 100000:
        raise BadScan("The scan is almost empty: there is not enough brain in it.")
    # Our training scans were skull-stripped (only the brain, black around it).
    filled = float((volume > 0).mean())
    if filled > 0.35:
        warnings.append("The scan does not look skull-stripped (" + str(int(filled * 100)) + "% of it is not black). "
                        "OncoTrack learned on brain-only scans, so results on this scan are less reliable.")
    return scan, volume, zooms, warnings


# --- Step 2: slices, exactly like make_slices.py ---
def make_slices(volume):
    top = np.percentile(volume[volume > 0], 99.5)
    volume = np.clip(volume, 0, top) / top
    images, numbers = [], []
    for i in range(volume.shape[2]):
        piece = volume[:, :, i]
        if np.sum(piece > 0) < MIN_BRAIN_PIXELS:
            continue
        small = resize(piece, (SLICE_SIZE, SLICE_SIZE), order=1, preserve_range=True, anti_aliasing=True)
        small = np.rot90(small)
        # Same rounding as saving a PNG (0..255) and reading it back
        images.append((small * 255).astype(np.uint8))
        numbers.append(i)
    if len(images) < 10:
        raise BadScan("Only " + str(len(images)) + " slices contain brain. That is too few for a brain MRI.")
    return np.stack(images), numbers


# --- Step 3 + 4: U-Net, cut-off, false alarm checker ---
def settings():
    # The cut-off and the volume correction learned on the VALIDATION patients
    cutoffs = pd.read_csv(os.path.join(RESULTS_FOLDER, "cutoff_choice.csv"))
    cutoff = float(cutoffs.loc[cutoffs["val_dice"].idxmax(), "cutoff"])
    summary = pd.read_csv(os.path.join(RESULTS_FOLDER, "volume_summary_model.csv"))
    factor = float(summary["correction_factor"][0])
    min_mm3 = float(summary["min_mm3"][0]) if "min_mm3" in summary else 0.0
    rule = pd.read_csv(os.path.join(RESULTS_FOLDER, "change_rule_model.csv"))
    return cutoff, factor, float(rule["threshold_pct"][0]), min_mm3


def load_unet():
    from tensorflow import keras
    # unet_app.keras = best_model.keras without the extra numbers that only training needs (31 MB, not 93)
    return keras.models.load_model(os.path.join(MODEL_FOLDER, "unet_app.keras"), compile=False)


def load_filter():
    checker = joblib.load(os.path.join(MODEL_FOLDER, "false_alarm_model.pkl"))
    curve = joblib.load(os.path.join(MODEL_FOLDER, "confidence_model.pkl"))     # tumour_confidence.py
    return checker, curve


def saved_confidence(file_bytes):
    # The U-Net takes minutes on a small server. For our own sample scans its output was saved
    # earlier (make_online.py). The name is a fingerprint of the file, so only that exact file matches.
    path = os.path.join(ONLINE_FOLDER, "unet_output", hashlib.md5(file_bytes).hexdigest() + ".npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as file:
        return file["confidence"].astype(np.float32) / 255


def unet_confidence(pictures, unet):
    confidence = unet.predict(model_input(pictures, unet.input_shape[-1]), batch_size=2, verbose=0)[..., 0]
    return np.round(confidence * 255) / 255     # same 0..255 rounding as the saved confidence files


def find_tumours(images, confidence, checker, curve, cutoff):
    pictures = images.astype(np.float32) / 255
    blob_map = label(confidence > cutoff)
    blobs = blob_features(pictures, confidence, blob_map)
    if len(blobs) == 0:
        return np.zeros_like(blob_map, dtype=bool), 0, 0, blob_map, {}
    keep = checker.predict(blobs[FEATURES].values)
    kept = blobs["blob"].values[keep == 1]
    chances = dict(zip(blobs["blob"], chance_real(blobs, checker, curve)))
    return np.isin(blob_map, kept), len(blobs), int((keep == 0).sum()), blob_map, chances


# --- Step 5: measure, like measure.py ---
def longest_diameter_mm(region_image, pixel_mm):
    # Longest line across the tumour on any one slice, in mm (same as measure.py)
    longest = 0.0
    for piece in region_image:
        if piece.any():
            longest = max(longest, regionprops(piece.astype(np.uint8))[0].feret_diameter_max)
    return longest * pixel_mm


def location(centre, n_slices):
    z, row, col = centre
    side = "right" if col > SLICE_SIZE / 2 else "left"
    front_back = "front" if row < SLICE_SIZE / 2 else "back"
    up_down = "upper" if z > n_slices / 2 else "lower"
    return side + ", " + front_back + ", " + up_down


def measure(mask, numbers, scan, zooms, factor, min_mm3):
    shape = scan.shape[:3]
    voxel_mm3 = (zooms[0] * shape[0] / SLICE_SIZE) * (zooms[1] * shape[1] / SLICE_SIZE) * zooms[2]
    # Remove tiny blobs (minimum size learned on validation scans in measure.py)
    if min_mm3 > 0:
        blob_map = label(mask)
        sizes = np.bincount(blob_map.ravel()) * voxel_mm3
        big = np.nonzero(sizes >= min_mm3)[0]
        mask = np.isin(blob_map, big[big > 0])
    tumour_map = label(mask)
    pixel_mm = (zooms[0] * shape[0] + zooms[1] * shape[1]) / 2 / SLICE_SIZE
    rows = []
    for region in regionprops(tumour_map):
        # Width corrected like the volume: volume x factor -> width x cube root of factor
        diameter = longest_diameter_mm(region.image, pixel_mm) * factor ** (1 / 3)
        rows.append({"tumour": region.label,
                     "volume_cm3": round(region.area * voxel_mm3 / 1000 * factor, 3),
                     "diameter_mm": round(diameter, 1),
                     "measurable": bool(diameter >= MEASURABLE_MM),
                     "location": location(region.centroid, mask.shape[0]),
                     "slice": numbers[int(region.centroid[0])]})
    tumours = pd.DataFrame(rows, columns=["tumour", "volume_cm3", "diameter_mm", "measurable", "location", "slice"])
    total = round(mask.sum() * voxel_mm3 / 1000 * factor, 3)
    # Voxel size of the slice stack in mm (between slices, row, column), for the 3D view
    mm = np.array([zooms[2], shape[0] * zooms[0] / SLICE_SIZE, shape[1] * zooms[1] / SLICE_SIZE])
    return tumours, total, mm, mask


def analyse(file_bytes, file_name, get_unet, checker, curve):
    # Everything for one uploaded scan, as plain numbers (so Streamlit can cache it)
    cutoff, factor, _, min_mm3 = settings()
    scan, volume, zooms, warnings = open_scan(file_bytes, file_name)
    images, numbers = make_slices(volume)
    confidence = saved_confidence(file_bytes)
    saved = confidence is not None
    if not saved:
        confidence = unet_confidence(images.astype(np.float32) / 255, get_unet())
    mask, n_blobs, n_removed, blob_map, chances = find_tumours(images, confidence, checker, curve, cutoff)
    tumours, total, mm, mask = measure(mask, numbers, scan, zooms, factor, min_mm3)
    # Confidence of each tumour = the chance of the blob it came from
    tumour_map = label(mask)
    tumours["confidence"] = [chances[blob_map[tumour_map == t][0]] for t in tumours["tumour"]]
    return {"name": file_name, "images": images, "numbers": numbers, "mask": mask, "tumours": tumours,
            "total_cm3": total, "count": len(tumours), "measurable": int(tumours["measurable"].sum()), "mm": mm, "warnings": warnings,
            "blobs": n_blobs, "removed": n_removed, "cutoff": cutoff, "factor": factor, "saved": saved}


# --- Two uploads of the same patient: grew / shrank / unclear, like compare.py ---
def change_call(before_cm3, after_cm3, threshold):
    if before_cm3 == 0 and after_cm3 == 0:
        return "none", float("nan")
    if before_cm3 == 0:
        return "new", float("nan")
    if after_cm3 == 0:
        return "gone", -100.0
    change = (after_cm3 - before_cm3) / before_cm3 * 100
    if change > threshold:
        return "grew", change
    if change < -threshold:
        return "shrank", change
    return "unclear", change
