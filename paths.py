# paths.py
# Where the dashboard finds the scans and the result tables.
#
# On my computer: the real study patients (data/ and outputs/, never on GitHub).
# Online: those folders do not exist, so the app shows the made-up patients in demo/
# (drawn by make_demo.py). Everything else in the app is exactly the same.
# To try the online version at home, set ONCOTRACK_DEMO=1 before starting the app.

import os
import numpy as np

DEMO = os.environ.get("ONCOTRACK_DEMO") == "1" or not os.path.isdir("data/slices/test/images")

if DEMO:
    TABLE_FOLDER = "demo/tables"      # volumes, tumours, changes of the shown patients
else:
    TABLE_FOLDER = "results"
TEST_FOLDER = "data/slices/test"
CLEAN_FOLDER = "outputs/final_masks"  # measure.py: cleaned masks without tiny blobs
RAW_FOLDER = "data/raw"
RESULTS_FOLDER = "results"            # settings and accuracy, always from the real study


def load_demo(scan_id):
    # One made-up scan: images, experts (the tumours we drew), ours (the model's mask), numbers, mm
    with np.load(os.path.join("demo/scans", scan_id + ".npz")) as file:
        return {name: file[name] for name in file.files}


def sample_scans():
    # Scans to try on the "Analyse a new scan" page: name -> list of 1 or 2 files
    samples = {
        "Made-up patient, 2 scans": ["demo/raw/DEMO02_01-t1c.nii.gz", "demo/raw/DEMO02_02-t1c.nii.gz"],
        "Made-up patient, 1 scan": ["demo/raw/DEMO03_01-t1c.nii.gz"],
        "Made-up CT scan (gets refused)": ["demo/raw/made_up_ct.nii.gz"],
    }
    if not DEMO:
        samples["Real test patient BMETS0002, 2 scans"] = ["data/raw/BMETS0002_01-t1c.nii.gz",
                                                           "data/raw/BMETS0002_02-t1c.nii.gz"]
    return {name: files for name, files in samples.items() if all(os.path.exists(f) for f in files)}
