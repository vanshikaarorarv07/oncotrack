# split_data.py
# Phase 2: put every PATIENT into train, validation or test.
# We split by patient (not by slice) so the model is never tested
# on a patient it has already seen during training.

import os
import glob
import random
import csv

raw_folder = "data/raw"
output_csv = "data/splits.csv"

# --- Step 1: find all the patients we have ---
# File names look like BMETS0001_01-t1c.nii.gz
# The patient ID is the part before the "_": BMETS0001
patients = []
for path in glob.glob(os.path.join(raw_folder, "*-t1c.nii.gz")):
    file_name = os.path.basename(path)       # BMETS0001_01-t1c.nii.gz
    patient_id = file_name.split("_")[0]     # BMETS0001
    if patient_id not in patients:
        patients.append(patient_id)

patients.sort()
print("Patients found:", len(patients))

# --- Step 2: shuffle the patients ---
# random.seed(42) makes the shuffle the same every time we run,
# so the split never changes by accident.
random.seed(42)
random.shuffle(patients)

# --- Step 3: work out how many patients go in each group (70/15/15) ---
n_total = len(patients)
n_train = round(n_total * 0.70)
n_val = round(n_total * 0.15)
n_test = n_total - n_train - n_val

train_patients = patients[:n_train]
val_patients = patients[n_train:n_train + n_val]
test_patients = patients[n_train + n_val:]

print("Train:", n_train, "| Validation:", n_val, "| Test:", n_test)

# --- Step 4: save the split to a CSV file (like a small Excel table) ---
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["patient", "split"])
    for p in train_patients:
        writer.writerow([p, "train"])
    for p in val_patients:
        writer.writerow([p, "val"])
    for p in test_patients:
        writer.writerow([p, "test"])

print("Saved to", output_csv)

# --- Step 5: safety check: no patient may be in two groups ---
overlap = (set(train_patients) & set(val_patients)) | \
          (set(train_patients) & set(test_patients)) | \
          (set(val_patients) & set(test_patients))
if len(overlap) == 0:
    print("Check passed: no patient is in two groups")
else:
    print("PROBLEM: these patients are in two groups:", overlap)
