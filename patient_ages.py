# patient_ages.py
# The patient's age at each scan, so the timeline can show months since the first scan.

import os
import pandas as pd
from paths import ONLINE, ONLINE_FOLDER

CLINICAL_FILE = "data/clinical.tsv"


def from_clinical():
    clinical = pd.read_csv(CLINICAL_FILE, sep="\t", encoding="latin-1")
    clinical.columns = [c.strip() for c in clinical.columns]
    columns = ["Age at Imaging (first MRI after diagnosis)", "Age at Imaging (second MRI after diagnosis)",
               "Age at Imaging (third MRI after diagnosis)", "Age at Imaging (fourth MRI after diagnosis)"]
    ages = {}
    for _, row in clinical.iterrows():
        values = []
        if row["MRI without metastases"] == "Yes":
            values.append(row["Age at imaging (MRI without metastases)"])
        values = values + [row[c] for c in columns if not pd.isna(row[c])]
        ages[row["Case ID"]] = values
    return ages


def load():
    # Online there is no clinical file: only the time since the first scan
    if ONLINE:
        table = pd.read_csv(os.path.join(ONLINE_FOLDER, "times.csv"))
        return table.groupby("patient")["years"].apply(list).to_dict()
    return from_clinical()
