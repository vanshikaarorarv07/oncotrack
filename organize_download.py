# organize_download.py
# Helper for Phase 2 (not one of the 11 main files).
# When Aspera downloads whole scan folders, the files land in subfolders like
#   data/raw/PKG - UCSD-BMETS-Longitudinal/UCSD-BMETS-Longitudinal/BMETS0003_01/...
# and include MRI types we don't use (adc, dwi, t2f, ...).
# This script MOVES only the t1c and seg files up into data/raw.
# It deletes nothing: the leftover folders stay until you remove them yourself.

import os
import glob
import shutil

raw_folder = "data/raw"

moved = 0
skipped = 0

# Look in every subfolder of data/raw for t1c and seg files
for ending in ["-t1c.nii.gz", "-seg.nii.gz"]:
    pattern = os.path.join(raw_folder, "**", "*" + ending)
    for path in glob.glob(pattern, recursive=True):
        # Files already directly in data/raw are fine, leave them
        if os.path.dirname(path) == raw_folder:
            continue
        new_path = os.path.join(raw_folder, os.path.basename(path))
        if os.path.exists(new_path):
            skipped = skipped + 1
        else:
            shutil.move(path, new_path)
            moved = moved + 1

print("Moved", moved, "files into", raw_folder, "| already there:", skipped)

# Check: does every MRI have its mask, and every mask its MRI?
mri_scans = set()
mask_scans = set()
for path in glob.glob(os.path.join(raw_folder, "*-t1c.nii.gz")):
    mri_scans.add(os.path.basename(path).replace("-t1c.nii.gz", ""))
for path in glob.glob(os.path.join(raw_folder, "*-seg.nii.gz")):
    mask_scans.add(os.path.basename(path).replace("-seg.nii.gz", ""))

patients = set()
for scan in mri_scans:
    patients.add(scan.split("_")[0])

print("Scans:", len(mri_scans), "| Patients:", len(patients))
if mri_scans - mask_scans:
    print("MRI without mask:", sorted(mri_scans - mask_scans))
if mask_scans - mri_scans:
    print("Mask without MRI:", sorted(mask_scans - mri_scans))
if mri_scans == mask_scans:
    print("Check passed: every MRI has its mask")
