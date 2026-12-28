# make_slices.py
# Phase 2: cut every 3D scan into 2D slices (like slicing bread)
# and save each slice as a picture, in the train / val / test folder
# that split_data.py chose for its patient.

import os
import glob
import csv
import shutil
import numpy as np
import nibabel as nib
from skimage.transform import resize
from PIL import Image

raw_folder = "data/raw"
split_csv = "data/splits.csv"
slices_folder = "data/slices"

# Every slice becomes 256 x 256 pixels.
# Our scans cover about 25 cm, so 256 pixels = about 1 mm per pixel,
# the same for every patient, even if their scans were made differently.
slice_size = 256

# A slice must have at least this many brain pixels to be kept
# (slices above the head or below the brain are just black)
min_brain_pixels = 1000


# --- Step 1: read which patient goes where (from split_data.py) ---
patient_split = {}   # e.g. {"BMETS0001": "test", "BMETS0002": "train"}
with open(split_csv) as f:
    reader = csv.DictReader(f)
    for row in reader:
        patient_split[row["patient"]] = row["split"]

# Delete slices from an earlier run first. If the split changed (e.g. after
# downloading more patients), old slices could sit in the wrong folder,
# and a patient would end up in both train and test (data leakage).
# Only data/slices is deleted: these are pictures we can always make again.
if os.path.exists(slices_folder):
    shutil.rmtree(slices_folder)

# Make the folders: data/slices/train/images, data/slices/train/masks, ...
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(slices_folder, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(slices_folder, split, "masks"), exist_ok=True)


# --- Step 2: go through every scan ---
mri_paths = sorted(glob.glob(os.path.join(raw_folder, "*-t1c.nii.gz")))

for mri_path in mri_paths:
    file_name = os.path.basename(mri_path)          # BMETS0001_01-t1c.nii.gz
    scan_id = file_name.replace("-t1c.nii.gz", "")  # BMETS0001_01
    patient_id = scan_id.split("_")[0]              # BMETS0001
    split = patient_split[patient_id]               # train / val / test

    mask_path = mri_path.replace("-t1c.nii.gz", "-seg.nii.gz")

    # Open both files and turn them the same standard way round,
    # so slice direction [:, :, i] always means "from the top of the head"
    mri_file = nib.as_closest_canonical(nib.load(mri_path))
    mask_file = nib.as_closest_canonical(nib.load(mask_path))
    mri = mri_file.get_fdata()
    mask = mask_file.get_fdata()

    # --- Step 3: normalise brightness to 0..1 ---
    # Every MRI machine gives different numbers (one scan's max is 8,000,
    # another's is 30,000), so we put every scan on the same scale.
    # We use the 99.5th percentile instead of the max, so a few
    # super-bright pixels don't make the rest of the picture dark.
    brain_values = mri[mri > 0]
    top = np.percentile(brain_values, 99.5)
    mri = np.clip(mri, 0, top) / top

    # --- Step 4: tumour mask: 1 = tumour (labels 1 or 3), 0 = not tumour ---
    tumour = ((mask == 1) | (mask == 3)).astype(np.float32)

    # --- Step 5: cut into slices and save each one ---
    saved = 0
    saved_with_tumour = 0
    for i in range(mri.shape[2]):
        mri_slice = mri[:, :, i]
        tumour_slice = tumour[:, :, i]

        # Skip slices that are (almost) all black: no brain on them
        if np.sum(mri_slice > 0) < min_brain_pixels:
            continue

        # Resize to 256 x 256.
        # The MRI is smoothed (order=1). The mask is NOT smoothed (order=0),
        # because a pixel must stay exactly 0 or 1, never 0.5.
        mri_small = resize(mri_slice, (slice_size, slice_size), order=1,
                           preserve_range=True, anti_aliasing=True)
        tumour_small = resize(tumour_slice, (slice_size, slice_size), order=0,
                              preserve_range=True, anti_aliasing=False)

        # Turn the slice the right way up (same as in view_scan.py)
        mri_small = np.rot90(mri_small)
        tumour_small = np.rot90(tumour_small)

        # Pictures store numbers 0..255, so multiply up
        mri_picture = (mri_small * 255).astype(np.uint8)
        mask_picture = (tumour_small * 255).astype(np.uint8)

        # File name: BMETS0001_01_117.png (scan + slice number)
        picture_name = scan_id + "_" + str(i).zfill(3) + ".png"
        Image.fromarray(mri_picture).save(
            os.path.join(slices_folder, split, "images", picture_name))
        Image.fromarray(mask_picture).save(
            os.path.join(slices_folder, split, "masks", picture_name))

        saved = saved + 1
        if tumour_small.sum() > 0:
            saved_with_tumour = saved_with_tumour + 1

    print(scan_id, "->", split, "|", saved, "slices saved,",
          saved_with_tumour, "with tumour")

print("Done. Slices are in", slices_folder)
