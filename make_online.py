# make_online.py
# Prepares the small folder online/, so the app also works on the internet.
#
# It holds 2 of the 7 TEST patients (never seen in training): the slices, the expert's tumours
# and our model's tumours, exactly as the dashboard shows them at home.
# The scans come from UCSD-BMETS-Longitudinal (TCIA), licence CC BY 4.0. See online/README.md.
#
# Run:  python make_online.py

import glob
import hashlib
import os
import shutil
import numpy as np
import pandas as pd
import nibabel as nib
from PIL import Image

import patient_ages
from paths import TEST_FOLDER, CLEAN_FOLDER, RAW_FOLDER, ONLINE_FOLDER
from brain3d import voxel_mm
from analyse_upload import load_unet, make_slices, open_scan, unet_confidence

PATIENTS = ["BMETS0002", "BMETS0016"]     # one that grew, one that shrank
SAMPLES = ["BMETS0002_01", "BMETS0002_02"]     # whole scans to try on the "Analyse a new scan" page

for folder in ("scans", "raw", "unet_output"):
    os.makedirs(os.path.join(ONLINE_FOLDER, folder), exist_ok=True)

volumes = pd.read_csv("results/volumes_model.csv")
for scan_id in volumes["scan"]:
    if scan_id.split("_")[0] not in PATIENTS:
        continue
    paths = sorted(glob.glob(os.path.join(TEST_FOLDER, "images", scan_id + "_*.png")))
    images = np.stack([np.array(Image.open(p)) for p in paths])
    experts = np.stack([np.array(Image.open(p.replace("images", "masks"))) > 127 for p in paths])
    numbers = [int(os.path.basename(p).rsplit("_", 1)[1][:-4]) for p in paths]
    ours = np.load(os.path.join(CLEAN_FOLDER, scan_id + ".npy")).astype(bool)
    np.savez_compressed(os.path.join(ONLINE_FOLDER, "scans", scan_id + ".npz"), images=images,
                        experts=experts, ours=ours, numbers=numbers, mm=voxel_mm(scan_id))
    print(scan_id, len(numbers), "slices")

# Only the time since the first scan goes online, not the patient's age
rows = []
for patient in PATIENTS:
    ages = patient_ages.from_clinical()[patient]
    rows += [{"patient": patient, "years": round(age - ages[0], 1)} for age in ages]
pd.DataFrame(rows).to_csv(os.path.join(ONLINE_FOLDER, "times.csv"), index=False)

# The samples, and the U-Net's output on them (it takes minutes on a small server, so we save it)
unet = load_unet()
for scan_id in SAMPLES:
    path = shutil.copy(os.path.join(RAW_FOLDER, scan_id + "-t1c.nii.gz"), os.path.join(ONLINE_FOLDER, "raw"))
    with open(path, "rb") as file:
        file_bytes = file.read()
    images, _ = make_slices(open_scan(file_bytes, path)[1])
    confidence = unet_confidence(images.astype(np.float32) / 255, unet)
    np.savez_compressed(os.path.join(ONLINE_FOLDER, "unet_output", hashlib.md5(file_bytes).hexdigest() + ".npz"),
                        confidence=np.round(confidence * 255).astype(np.uint8))

# A box of made-up CT values (air = -1000), to show that the app refuses CT scans
ct = np.full((80, 80, 60), -1000, dtype=np.int16)
ct[20:60, 20:60, 10:50] = 40
nib.save(nib.Nifti1Image(ct, np.diag([3, 3, 3, 1])), os.path.join(ONLINE_FOLDER, "raw", "made_up_ct.nii.gz"))
