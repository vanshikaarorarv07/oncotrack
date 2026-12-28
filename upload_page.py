# upload_page.py
# Phase 8 (extra): upload a new brain MRI and run OncoTrack on it (app.py opens this page).
#
# The work is done in analyse_upload.py, with the same models and settings as the study.
# The uploaded file is kept in the app's memory and never written to disk.
# There is no expert mask for an uploaded scan, so the result cannot be checked here.

import hashlib
import os
import numpy as np
import streamlit as st
from skimage.segmentation import find_boundaries

from analyse_upload import BadScan, analyse, load_unet, load_filter, settings, change_call
from brain3d import meshes_from_volume, brain_figure, tumour_meshes
from paths import ONLINE, CREDIT, sample_scans
from report import build_report
from review import (review_table, close_up_card, confidence_note, removed_tumours, reviewed_volume,
                    reviewed_mask, is_checked)

OURS_RGB = [251, 146, 60]
CALL_COLOURS = {"grew": "red", "new": "red", "shrank": "green", "gone": "green",
                "unclear": "orange", "none": "gray"}


class SampleScan:
    # A sample file that behaves like an uploaded file
    def __init__(self, path):
        self.name, self.path = os.path.basename(path), path

    def getvalue(self):
        with open(self.path, "rb") as file:
            return file.read()


@st.cache_resource(show_spinner="Loading the models...")
def unet():
    # Loaded once for everybody, then kept in memory
    return load_unet()


@st.cache_resource(show_spinner=False)
def filter_models():
    return load_filter()


@st.cache_data(show_spinner=False, max_entries=4)
def run(file_bytes, file_name):
    checker, curve = filter_models()
    try:
        return analyse(file_bytes, file_name, unet, checker, curve), None
    except BadScan as problem:
        return None, str(problem)


@st.cache_data(show_spinner="Building the 3D brain...", max_entries=4)
def brain(file_bytes, file_name):
    result, _ = run(file_bytes, file_name)
    return meshes_from_volume(result["images"].astype(np.float32) / 255, result["mask"], result["mm"])


def outlined(image, mask):
    picture = np.stack([image, image, image], axis=-1).astype(np.uint8)
    picture[find_boundaries(mask, mode="inner")] = OURS_RGB
    return picture


# --- Header ---
with st.card("Analyse a new MRI scan",
             caption="Upload a brain MRI and OncoTrack finds, counts and measures the tumours", key="anim-brain"):
    st.warning("Model result, not a diagnosis. A doctor must check every result. "
               "OncoTrack supports doctors; it does not diagnose or recommend treatment.",
               icon=":material/medical_information:")
    st.markdown(
        "**What to upload:** a 3D brain MRI **with contrast (T1c)**, skull-stripped, as a NIfTI file "
        "(`.nii` or `.nii.gz`). That is the only kind of scan the model learned from.  \n"
        "**Not supported:** CT scans, other MRI types (T2, FLAIR), pictures (PNG/JPG) or DICOM folders. "
        "The model would still draw something on them, but it would be made up, so OncoTrack refuses "
        "files that clearly are not the right kind.")
    left, right = st.columns(2)
    first = left.file_uploader("Scan 1 (the earlier scan, or the only one)", type=["nii", "gz"], key="upload_1")
    second = right.file_uploader("Scan 2 (optional: a later scan of the SAME patient)", type=["nii", "gz"],
                                 key="upload_2")
    st.caption(":material/lock: The files are never written to disk. They stay in this app's memory until it is closed.")

    if ONLINE:
        st.caption(":material/warning: This is a public website. Do not upload private medical scans.")
    samples = sample_scans()
    sample = st.pills("No scan? Try a sample", list(samples), key="sample",
                      help="Used only when no file is uploaded above. Press it again to remove it.")

if first is None and second is None and sample:
    files = [SampleScan(path) for path in samples[sample]]
    first, second = files[0], files[1] if len(files) > 1 else None
    if "CT" not in sample:
        st.caption("This sample is one of the test patients. " + CREDIT)

if first is None:
    st.info("Upload a scan or pick a sample to start. A sample takes about a minute. Your own scan can take a few minutes.", icon=":material/upload_file:")
    st.stop()


# --- Analyse each uploaded scan ---
uploads = [u for u in [first, second] if u is not None]
results = []
for number, upload in enumerate(uploads, start=1):
    with st.spinner("Analysing scan " + str(number) + " (" + upload.name + ")... an uploaded scan can take a few minutes"):
        result, problem = run(upload.getvalue(), upload.name)
    if problem:
        st.error("**Scan " + str(number) + " (" + upload.name + ") was not analysed.** " + problem,
                 icon=":material/block:")
        st.stop()
    results.append((upload, result))


# --- What is left after the doctor's review (review.py) ---
_, _, threshold, _ = settings()
# One review per file: the key is a fingerprint of the file, so another scan never gets these ticks
keys = [hashlib.md5(u.getvalue()).hexdigest()[:10] + "_" + str(i) for i, (u, _) in enumerate(results)]


def volume_left(i):
    r = results[i][1]
    return reviewed_volume(r["total_cm3"], r["tumours"], removed_tumours(keys[i]))


def change_text(before_cm3, after_cm3):
    call, change = change_call(before_cm3, after_cm3, threshold)
    return call, call.capitalize() + ("" if np.isnan(change) else " ({:+.1f}%)".format(change))


# --- One scan at a time: numbers, 3D brain, tumour list, slice viewer ---
names = [u.name for u, _ in results]
if len(results) == 2:
    pick = st.segmented_control("Show scan", [0, 1], default=1, required=True,
                                format_func=lambda i: "Scan " + str(i + 1) + ": " + names[i], key="upload_pick")
else:
    pick = 0
upload, result = results[pick]

if result["saved"]:
    st.info("For the samples, the U-Net step was run earlier so you don't have to wait. "
            "The other steps run now. A scan you upload runs every step live.", icon=":material/bolt:")

for warning in result["warnings"]:
    st.warning(warning, icon=":material/warning:")

brain_col, side_col = st.columns([1, 1])
with side_col.card("Doctor review", caption="Untick every spot that is not a tumour. Everything updates straight away",
                   key="anim-changes"):
    tumours = result["tumours"].sort_values("volume_cm3", ascending=False)
    if len(tumours) == 0:
        st.info("No tumour found on this scan.")
        removed = set()
    else:
        removed = review_table(tumours, keys[pick])
    left_over = tumours[~tumours["tumour"].isin(removed)]
    with st.container(horizontal=True):
        st.metric("Model found", len(tumours), border=True,
                  help="The false alarm checker already removed {} of {} spots".format(result["removed"], result["blobs"]))
        st.metric("After review", len(left_over), border=True,
                  help="{} of them are measurable (at least 10 mm across)".format(int(left_over["measurable"].sum())))
        st.metric("Volume after review", "{:.2f} cm³".format(volume_left(pick)), border=True,
                  help="The model measured {:.2f} cm³".format(result["total_cm3"]))
    st.caption(confidence_note() + " Volumes are multiplied by {:.2f}, the correction learned on validation "
               "patients. Location is rough.".format(result["factor"]))

with brain_col.card("3D brain", caption="Built from the uploaded MRI. Drag to turn, scroll to zoom",
                    key="anim-brainside"):
    meshes = brain(upload.getvalue(), upload.name)
    if removed:
        meshes = tumour_meshes(meshes, result["mask"], result["mm"], removed)
    st.plotly_chart(brain_figure(meshes, left_over.set_index("tumour")["volume_cm3"].to_dict(), show_expert=False),
                    key="upload_brain", config={"displaylogo": False},
                    alt="3D model of the uploaded brain with tumours in orange")

with st.card("Look at one tumour", caption="Compare a spot with its surroundings before you keep or remove it",
             key="anim-closeup"):
    close_up_card(result["images"], result["mask"], result["numbers"], tumours, keys[pick])


# --- Change between the two scans (like compare.py) ---
if len(results) == 2:
    call, label = change_text(volume_left(0), volume_left(1))
    model_label = change_text(results[0][1]["total_cm3"], results[1][1]["total_cm3"])[1]
    with st.card("Change between the two scans", key="anim-timeline"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(label, color=CALL_COLOURS[call])
            st.caption("{:.2f} cm³ → {:.2f} cm³ in total. A change must be bigger than {}% to count as grew or "
                       "shrank (our typical mistake on a change, measured on validation patients), otherwise "
                       "it is unclear.".format(volume_left(0), volume_left(1), threshold))
        if removed_tumours(keys[0]) or removed_tumours(keys[1]):
            st.caption("After doctor review. The model alone said: " + model_label)
        st.caption(":material/info: OncoTrack cannot check that both scans are of the same patient. "
                   "Make sure they are.")


with st.card("Slice viewer", caption="Orange = OncoTrack outline, after your review", key="anim-viewer"):
    images, numbers = result["images"], result["numbers"]
    mask = reviewed_mask(result["mask"], removed)
    best = int(np.argmax(result["mask"].sum(axis=(1, 2)))) if result["mask"].any() else len(numbers) // 2
    k = st.slider("Slice", 0, len(numbers) - 1, best, key="upload_slice_" + keys[pick])
    show = st.toggle("OncoTrack outline", value=True, key="upload_outline")
    picture = outlined(images[k], mask[k]) if show else images[k]
    st.image(picture, caption=upload.name + ", slice " + str(numbers[k]), width=520,
             alt="Slice " + str(numbers[k]) + " of the uploaded scan with tumour outlines")


# --- PDF report (report.py): made only when the button is clicked ---
def upload_report():
    scans = [{"name": u.name[:40], "images": r["images"], "mask": r["mask"], "numbers": r["numbers"],
              "tumours": r["tumours"], "removed": removed_tumours(keys[i]), "checked": is_checked(keys[i]),
              "model_cm3": r["total_cm3"], "reviewed_cm3": volume_left(i)} for i, (u, r) in enumerate(results)]
    rows = []
    if len(results) == 2:
        rows = [["Scan 1 to scan 2",
                 change_text(results[0][1]["total_cm3"], results[1][1]["total_cm3"])[1],
                 change_text(volume_left(0), volume_left(1))[1]]]
    return build_report("Uploaded scan" + ("s" if len(results) == 2 else ""), scans, rows,
                        "A change must be bigger than {}% to count as grew or shrank.".format(threshold),
                        confidence_note())


with st.card("PDF report", caption="The model's result and your review", key="anim-report"):
    if not all(is_checked(k) for k in keys):
        st.caption("Not every scan is checked yet. The report will say so.")
    st.download_button("Download report", upload_report, file_name="oncotrack_report.pdf", mime="application/pdf",
                       icon=":material/picture_as_pdf:", key="upload_report", type="primary")
