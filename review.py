# review.py
# Phase 8 (extra): DOCTOR REVIEW. The model finds tumours, a doctor says which are real.
# Used by both dashboard pages. This idea is called "human in the loop".
#
# What the doctor removes is only remembered while the page is open. The model's own
# results in results/ never change, so our accuracy numbers stay honest.

import os
import numpy as np
import pandas as pd
import streamlit as st
from skimage.measure import label
from skimage.segmentation import find_boundaries

RESULTS_FOLDER = "results"
LOW, HIGH = 0.35, 0.5       # below LOW = "Low" confidence, from HIGH = "High"
OURS_RGB = [251, 146, 60]


def confidence_word(chance):
    if pd.isna(chance):
        return "-"
    return "High" if chance >= HIGH else "Medium" if chance >= LOW else "Low"


@st.cache_data
def confidence_note():
    # What the words mean, in numbers measured on the test patients (tumour_confidence.py)
    path = os.path.join(RESULTS_FOLDER, "confidence_check.csv")
    if not os.path.exists(path):
        return ""
    real = pd.read_csv(path).set_index("group")["really_real"] * 100
    return ("Confidence: on our test patients, {:.0f}% of High, {:.0f}% of Medium and {:.0f}% of Low "
            "tumours were real.".format(real["high"], real["medium"], real["low"]))


def removed_tumours(scan_key):
    # Tumour numbers the doctor removed on this scan
    return st.session_state.setdefault("removed", {}).get(scan_key, set())


def is_checked(scan_key):
    return st.session_state.setdefault("checked", {}).get(scan_key, False)


def review_table(tumours, scan_key):
    # The tumour list with a "Real?" tick box per tumour. Returns the removed tumour numbers.
    version = st.session_state.setdefault("review_version", {}).get(scan_key, 0)
    key = "review_" + scan_key + "_" + str(version)
    base_key = "base_" + key
    if key not in st.session_state or base_key not in st.session_state:
        # The table is (again) new on the page: start from what the doctor chose before
        st.session_state[base_key] = sorted(removed_tumours(scan_key))
    table = pd.DataFrame({
        "real": ~tumours["tumour"].isin(st.session_state[base_key]),
        "tumour": tumours["tumour"],
        "confidence": tumours["confidence"].map(confidence_word),
        "volume_cm3": tumours["volume_cm3"],
        "diameter_mm": tumours["diameter_mm"],
        "slice": tumours["slice"],
        "location": tumours["location"],
    }).reset_index(drop=True)
    edited = st.data_editor(
        table, key=key, hide_index=True, disabled=[c for c in table.columns if c != "real"],
        column_config={
            "real": st.column_config.CheckboxColumn("Real?", help="Untick a spot that is not a tumour"),
            "tumour": st.column_config.NumberColumn("Tumour", format="T%d"),
            "confidence": st.column_config.TextColumn("Confidence", help=confidence_note()),
            "volume_cm3": st.column_config.NumberColumn("cm³", format="%.3f"),
            "diameter_mm": st.column_config.NumberColumn("Width (mm)", format="%.1f"),
            "slice": st.column_config.NumberColumn("Slice", format="%d"),
            "location": "Location",
        })
    removed = set(edited.loc[~edited["real"], "tumour"].astype(int))
    st.session_state.setdefault("checked", {})
    if removed != removed_tumours(scan_key):
        st.session_state["checked"][scan_key] = False      # the list changed: check it again
    st.session_state["removed"][scan_key] = removed

    def undo():
        st.session_state["removed"][scan_key] = set()
        st.session_state["checked"][scan_key] = False
        st.session_state["review_version"][scan_key] = version + 1

    def save_check():
        st.session_state["checked"][scan_key] = st.session_state["check_" + scan_key]

    with st.container(horizontal=True, vertical_alignment="center"):
        st.session_state["check_" + scan_key] = is_checked(scan_key)
        st.checkbox("I have checked every tumour", key="check_" + scan_key, on_change=save_check)
        st.button("Undo all", icon=":material/undo:", key="undo_" + scan_key, on_click=undo,
                  disabled=len(removed) == 0)
    return removed


def reviewed_volume(model_cm3, tumours, removed):
    # Total volume without the removed tumours
    if not removed:
        return float(model_cm3)
    if len(removed) == len(tumours):
        return 0.0
    gone = tumours.loc[tumours["tumour"].isin(removed), "volume_cm3"].sum()
    return max(round(float(model_cm3 - gone), 3), 0.0)


def reviewed_mask(mask, removed):
    # The tumour mask without the removed tumours (same T-numbers as measure.py)
    if not removed:
        return mask
    return mask & ~np.isin(label(mask), list(removed))


def tumour_close_up(images, mask, numbers, tumour):
    # Two pictures for one tumour: the whole slice with a box, and a zoomed-in part.
    # We use the slice where this tumour is biggest.
    this = label(mask) == tumour
    k = int(np.argmax(this.sum(axis=(1, 2))))
    picture = np.stack([images[k]] * 3, axis=-1).astype(np.uint8)
    rows, columns = np.nonzero(this[k])
    half = max(24, int(max(np.ptp(rows), np.ptp(columns))) // 2 + 12)
    top = int(np.clip(rows.mean() - half, 0, 256 - 2 * half))
    left = int(np.clip(columns.mean() - half, 0, 256 - 2 * half))
    zoom = picture[top:top + 2 * half, left:left + 2 * half].copy()
    zoom = np.kron(zoom, np.ones((6, 6, 1), dtype=np.uint8))        # 6 times bigger
    outline = np.kron(this[k][top:top + 2 * half, left:left + 2 * half], np.ones((6, 6))) > 0
    zoom[find_boundaries(outline, mode="outer")] = OURS_RGB
    whole = picture.copy()
    whole[top:top + 2 * half, [left, left + 2 * half - 1]] = OURS_RGB
    whole[[top, top + 2 * half - 1], left:left + 2 * half] = OURS_RGB
    return whole, zoom, numbers[k]


def close_up_card(images, mask, numbers, tumours, scan_key):
    # "Look at one tumour": pick a T-number, see it on the MRI
    if len(tumours) == 0:
        return
    choice = st.selectbox("Look at tumour", tumours["tumour"].tolist(), key="look_" + scan_key,
                          format_func=lambda t: "T" + str(t))
    whole, zoom, number = tumour_close_up(images, mask, numbers, choice)
    a, b = st.columns(2)
    a.image(whole, caption="Slice " + str(number) + ", where T" + str(choice) + " is widest", width="stretch", alt="MRI slice with a box around T" + str(choice))
    b.image(zoom, caption="T" + str(choice) + " zoomed in", width="stretch", alt="Close-up of T" + str(choice))
