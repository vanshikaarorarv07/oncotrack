# paths.py
# Where the dashboard finds the scans.
#
# On my computer: all 7 test patients (data/ and outputs/, too big for GitHub).
# Online: those folders do not exist, so the app uses the 2 test patients in online/
# (prepared by make_online.py). Everything else in the app is exactly the same.
# To try the online version at home, set ONCOTRACK_ONLINE=1 before starting the app.

import glob
import os
import numpy as np

ONLINE = os.environ.get("ONCOTRACK_ONLINE") == "1" or not os.path.isdir("data/slices/test/images")

TEST_FOLDER = "data/slices/test"
CLEAN_FOLDER = "outputs/final_masks"  # measure.py: cleaned masks without tiny blobs
RAW_FOLDER = "data/raw"
RESULTS_FOLDER = "results"
ONLINE_FOLDER = "online"

# The dataset's rules ask for this credit wherever its scans are shown
CREDIT = ("Data: Correia de Verdier et al. (2026), UCSD-BMETS-Longitudinal, The Cancer Imaging Archive, "
          "[doi.org/10.7937/5ejb-9g94](https://doi.org/10.7937/5ejb-9g94), "
          "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Scans were resized and outlined. "
          "[Usage policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/): "
          "never try to identify a patient.")


def online_scans():
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ONLINE_FOLDER, "scans", "*.npz")))


def load_online(scan_id):
    # One scan: images, experts (the expert's mask), ours (the model's mask), numbers, mm (voxel size)
    with np.load(os.path.join(ONLINE_FOLDER, "scans", scan_id + ".npz")) as file:
        return {name: file[name] for name in file.files}


def sample_scans():
    # Scans to try on the "Analyse a new scan" page: name -> list of 1 or 2 files
    raw = os.path.join(ONLINE_FOLDER, "raw")
    samples = {
        "Test patient, 2 scans": [os.path.join(raw, "BMETS0002_01-t1c.nii.gz"), os.path.join(raw, "BMETS0002_02-t1c.nii.gz")],
        "Test patient, 1 scan": [os.path.join(raw, "BMETS0002_01-t1c.nii.gz")],
        "Made-up CT scan (gets refused)": [os.path.join(raw, "made_up_ct.nii.gz")],
    }
    return {name: files for name, files in samples.items() if all(os.path.exists(f) for f in files)}
