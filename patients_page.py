# patients_page.py
# Phase 8: the dashboard page for the study's TEST patients (app.py opens it).

# Streamlit turns this Python file into a web page (frontend and backend in one).
# It only READS what the other files made:
#   data/slices/test/...            the MRI slices + expert masks
#   outputs/final_masks/*.npy       our tumour masks (false_alarm_check.py + measure.py)
#   results/volumes_*.csv           volumes per scan (measure.py)
#   results/tumours_*.csv           each tumour: size + location (measure.py)
#   results/changes_*.csv           grew / shrank / unclear (compare.py)


import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from skimage.segmentation import find_boundaries

from ui import masthead
from analyse_upload import change_call
from brain3d import brain_meshes, brain_figure, tumour_meshes, voxel_mm
from report import build_report
from review import (review_table, close_up_card, confidence_note, removed_tumours, reviewed_volume,
                    reviewed_mask, is_checked)

from paths import DEMO, load_demo, TEST_FOLDER, CLEAN_FOLDER, TABLE_FOLDER, RESULTS_FOLDER
CLINICAL_FILE = "data/clinical.tsv"

# Outline colours: teal-cyan = expert, orange = OncoTrack.
# Not green + red, because many colour-blind people can't tell those two apart.
EXPERT_RGB = [34, 211, 238]
OURS_RGB = [251, 146, 60]

# Colour of each call: worse = red, better = green, can't tell = orange
CALL_COLOURS = {"grew": "red", "new": "red", "shrank": "green", "gone": "green",
                "unclear": "orange", "none": "gray"}
TONES = {"red": "#F87171", "green": "#34D399", "orange": "#FBBF24", "gray": "#94A3B8"}


# --- Which results do we show? ---
# "model" = the real U-Net + false alarm checker results.
# If those don't exist yet, we show the CHECK results made from the expert masks.
if os.path.exists(os.path.join(RESULTS_FOLDER, "volumes_model.csv")):
    MODE = "model"
else:
    MODE = "expert"
OUR_NAME = "OncoTrack" if MODE == "model" else "Slice masks (check)"


# --- Loading data (cached: read from disk once, then kept in memory) ---
@st.cache_data
def load_tables(mode):
    volumes = pd.read_csv(os.path.join(TABLE_FOLDER, "volumes_" + mode + ".csv"))
    tumours = pd.read_csv(os.path.join(TABLE_FOLDER, "tumours_" + mode + ".csv"))
    changes = pd.read_csv(os.path.join(TABLE_FOLDER, "changes_" + mode + ".csv"))
    summary = pd.read_csv(os.path.join(RESULTS_FOLDER, "volume_summary_" + mode + ".csv"))
    rule = pd.read_csv(os.path.join(RESULTS_FOLDER, "change_rule_" + mode + ".csv"))
    volumes["patient"] = volumes["scan"].str.split("_").str[0]
    # How sure we are that each tumour is real (tumour_confidence.py)
    confidence_file = os.path.join(TABLE_FOLDER, "tumour_confidence.csv")
    if mode == "model" and os.path.exists(confidence_file):
        tumours = tumours.merge(pd.read_csv(confidence_file), on=["scan", "tumour"], how="left")
    else:
        tumours["confidence"] = float("nan")
    factor = float(summary["correction_factor"][0]) if "correction_factor" in summary else 1.0
    return (volumes, tumours, changes, float(summary["typical_error_pct"][0]),
            float(rule["threshold_pct"][0]), factor)


@st.cache_data
def load_ages():
    # Age at each scan, so the timeline can show months since the first scan
    if DEMO:
        table = pd.read_csv(os.path.join(TABLE_FOLDER, "ages.csv"))
        return table.groupby("patient")["age"].apply(list).to_dict()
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


@st.cache_data
def load_scan(scan_id, mode):
    # Returns slice numbers, MRI slices, expert masks and our masks, all (slices, 256, 256)
    if DEMO:
        scan = load_demo(scan_id)
        return [int(n) for n in scan["numbers"]], scan["images"], scan["experts"], scan["ours"]
    paths = sorted(glob.glob(os.path.join(TEST_FOLDER, "images", scan_id + "_*.png")))
    numbers = [int(os.path.basename(p).rsplit("_", 1)[1][:-4]) for p in paths]
    images = np.stack([np.array(Image.open(p)) for p in paths])
    experts = np.stack([np.array(Image.open(p.replace("images", "masks"))) > 127 for p in paths])
    if mode == "model":
        ours = np.load(os.path.join(CLEAN_FOLDER, scan_id + ".npy"))
    else:
        ours = experts.copy()
    return numbers, images, experts, ours


@st.cache_data(show_spinner="Building the 3D brain...")
def load_brain(scan_id, mode):
    # 3D meshes of the brain and tumours for one scan (brain3d.py), made once and kept
    return brain_meshes(scan_id, mode)


@st.cache_data(show_spinner=False, max_entries=20)
def load_reviewed_brain(scan_id, mode, removed):
    return tumour_meshes(load_brain(scan_id, mode), load_scan(scan_id, mode)[3], voxel_mm(scan_id), removed)


def outlined_picture(image, expert, ours, show_expert, show_ours):
    # Grey MRI with coloured outlines: expert = teal-cyan (outside), ours = orange (inside)
    picture = np.stack([image, image, image], axis=-1).astype(np.uint8)
    if show_expert:
        picture[find_boundaries(expert, mode="outer")] = EXPERT_RGB
    if show_ours:
        picture[find_boundaries(ours, mode="inner")] = OURS_RGB
    return picture


volumes, tumours, changes, error_pct, change_threshold, factor = load_tables(MODE)
ages = load_ages()


if DEMO:
    st.info("These patients are **made up**: the brains and tumours were drawn by a program, because real patient "
            "scans are kept private. The model is the real one. Here \"expert\" means the tumours we drew. "
            "The volumes come out too big on these simple drawings, because the size correction was learned on real "
            "scans. The accuracy numbers come from the real study.",
            title="Online demo", icon=":material/science:")

if MODE == "expert":
    st.warning(
        "The U-Net is still training, so this page shows the expert's own slice masks in place of "
        "OncoTrack's masks. Use it to check the dashboard, not as results.",
        title="Check mode")


# --- Sidebar: choose a patient ---
with st.sidebar:
    st.header("Patient", anchor=False)
    patients = sorted(volumes["patient"].unique())
    patient = st.selectbox("Test patient", patients, key="patient")
    st.caption("Made-up patients. The models never saw them during training." if DEMO else
               "Only test patients are shown: the models never saw them during training.")
    st.divider()
    st.caption("Typical volume error: " + str(error_pct) + " %. "
               "A change must be bigger than " + str(change_threshold) +
               " % to count as grew or shrank, otherwise it is unclear. "
               "That limit is our typical mistake on a change, measured on validation patients.")
    if factor != 1.0:
        st.caption("Volumes are multiplied by " + str(round(factor, 2)) + ", because the model draws "
                   "tumours too small (factor learned on validation patients). The outlines are not changed.")
    st.caption("The models learned from UCSD-BMETS-Longitudinal (TCIA), CC BY 4.0." if DEMO else
               "Data: UCSD-BMETS-Longitudinal (TCIA), CC BY 4.0.")

patient_scans = volumes[volumes["patient"] == patient].sort_values("scan").reset_index(drop=True)
patient_changes = changes[changes["patient"] == patient]
scan_ids = patient_scans["scan"].tolist()
patient_ages = ages.get(patient, [])


# --- Masthead (ui.py): patient title, film-tray drawing, 4 key numbers ---
first, last = patient_scans.iloc[0], patient_scans.iloc[-1]
n_scans = len(scan_ids)
if len(patient_ages) == n_scans and n_scans > 1:
    span = (patient_ages[-1] - patient_ages[0]) * 12
    line = (str(n_scans) + " MRI scans over about " + str(int(round(span))) + " months, "
            "measured by " + OUR_NAME + " and checked against the expert")
else:
    line = str(n_scans) + " MRI scans, measured by " + OUR_NAME + " and checked against the expert"

if len(patient_changes) > 0:
    latest = patient_changes.iloc[-1]
    latest_call = latest["our_call"]
    if pd.isna(latest["our_change_pct"]):
        change_note = "vs scan " + latest["from_scan"][-2:]
    else:
        change_note = "{:+.1f}% vs scan {}".format(latest["our_change_pct"], latest["from_scan"][-2:]).replace("-", "−")
    change_stat = {"label": "Latest change", "text": latest_call.capitalize(),
                   "tone": latest_call, "cmp": change_note}
else:
    change_stat = {"label": "Latest change", "text": "None", "cmp": "Only one scan"}

masthead(
    title="Patient " + patient,
    line=line,
    note="Research prototype. It supports doctors and does not diagnose or recommend treatment.",
    mode="Model results" if MODE == "model" else "Check mode",
    films={"labels": [s[-2:] for s in scan_ids],
           "volumes": [round(float(v), 2) for v in patient_scans["our_cm3"]]},
    stats=[
        {"label": "Scans", "value": n_scans, "cmp": "Made-up patient" if DEMO else "Test patient, unseen in training"},
        {"label": "Measurable tumours (≥10 mm)", "value": int(last.get("our_measurable", last["our_count"])),
         "cmp": "Expert " + str(int(last.get("expert_measurable", last["expert_count"]))) + " · plus "
                + str(int(last["our_count"] - last.get("our_measurable", 0))) + " small spots"},
        {"label": "Latest tumour volume", "value": float(last["our_cm3"]), "decimals": 2, "unit": "cm³",
         "cmp": "Expert " + "{:.2f}".format(last["expert_cm3"]) + " cm³"},
        change_stat,
    ],
    figure_label="Each film is one scan of " + patient + "; the dot on it is sized by the tumour volume.",
)


# --- What is left after the doctor's review (review.py) ---
def scan_table(scan_id):
    return tumours[tumours["scan"] == scan_id].sort_values("volume_cm3", ascending=False)


def after_review(scan_id):
    model_cm3 = patient_scans.set_index("scan").loc[scan_id, "our_cm3"]
    return reviewed_volume(model_cm3, scan_table(scan_id), removed_tumours(scan_id))


def change_after_review(scan_a, scan_b):
    # Grew / shrank / unclear again, with the volumes after review (same rule as compare.py)
    call, change = change_call(after_review(scan_a), after_review(scan_b), change_threshold)
    return call, call.capitalize() + ("" if np.isnan(change) else " ({:+.1f}%)".format(change))


# --- 3D brain (brain3d.py) + doctor review ---
# The review list runs before the 3D picture, so a tick changes the picture straight away
brain_col, side_col = st.columns([1, 1])
brain_card = brain_col.card("3D brain", caption="Built from this patient's own MRI. Drag to turn, scroll to zoom",
                            key="anim-brain")
with brain_card:
    with st.container(horizontal=True, vertical_alignment="center"):
        brain_scan = st.segmented_control("Scan", scan_ids, default=scan_ids[-1], required=True,
                                          format_func=lambda s: "Scan " + s[-2:], key="brain_scan_" + patient,
                                          label_visibility="collapsed")
        brain_expert = st.toggle("Expert tumours", value=True, key="brain_expert")

with side_col.card("Doctor review", caption="Untick every spot that is not a tumour. Everything updates straight away",
                   key="anim-brainside"):
    scan_tumours = scan_table(brain_scan)
    if len(scan_tumours) == 0:
        st.info("No tumour found on this scan.")
        removed = set()
    else:
        removed = review_table(scan_tumours, brain_scan)
    left_over = scan_tumours[~scan_tumours["tumour"].isin(removed)]
    model_cm3 = patient_scans.set_index("scan").loc[brain_scan, "our_cm3"]
    with st.container(horizontal=True):
        st.metric("Model found", len(scan_tumours), border=True)
        st.metric("After review", len(left_over), border=True)
        st.metric("Volume after review", "{:.2f} cm³".format(after_review(brain_scan)), border=True,
                  help="The model measured {:.2f} cm³".format(model_cm3))
    st.caption(confidence_note() + " T-numbers match the 3D view. Location is rough. "
               "Your ticks are forgotten when the page is closed, and never change the model's accuracy results.")

with brain_card:
    meshes = load_brain(brain_scan, MODE)
    if removed:
        meshes = load_reviewed_brain(brain_scan, MODE, tuple(sorted(removed)))
    st.plotly_chart(brain_figure(meshes, left_over.set_index("tumour")["volume_cm3"].to_dict(), brain_expert, OUR_NAME),
                    key="brain3d", config={"displaylogo": False},
                    alt="3D model of the brain of " + brain_scan + " with tumours in orange")

with st.card("Look at one tumour", caption="Compare a spot with its surroundings before you keep or remove it",
             key="anim-closeup"):
    look_numbers, look_images, _, look_mask = load_scan(brain_scan, MODE)
    close_up_card(look_images, look_mask, look_numbers, scan_tumours, brain_scan)


# --- Timeline (Plotly) + changes table ---
left, right = st.columns([3, 2])

with left.card("Tumour volume over time",
               caption="Total volume of all tumours per scan", key="anim-timeline"):
    if len(patient_ages) == len(scan_ids):
        months = [(a - patient_ages[0]) * 12 for a in patient_ages]
        x_title = "Months since first scan (rough: ages are rounded)"
    else:
        months = list(range(1, len(scan_ids) + 1))
        x_title = "Scan number"
    labels = [s[-2:] for s in scan_ids]
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=months, y=patient_scans["expert_cm3"], name="Expert", mode="lines+markers",
        line=dict(dash="dash", color="#22D3EE", width=2), marker=dict(symbol="square", size=7),
        hovertemplate="Expert: %{y:.2f} cm³<extra></extra>"))
    figure.add_trace(go.Scatter(
        x=months, y=patient_scans["our_cm3"], name=OUR_NAME, mode="lines+markers",
        line=dict(color="#FB923C", width=3), marker=dict(size=9, line=dict(color="#FED7AA", width=1)),
        text=["scan " + l for l in labels],
        hovertemplate="%{text}: %{y:.2f} cm³<extra>" + OUR_NAME + "</extra>",
        error_y=dict(type="percent", value=error_pct, visible=True, color="rgba(251,146,60,0.45)", thickness=1.2, width=4)))
    if any(removed_tumours(s) for s in scan_ids):
        figure.add_trace(go.Scatter(
            x=months, y=[after_review(s) for s in scan_ids], name="After review", mode="lines+markers",
            line=dict(color="#A78BFA", width=2), marker=dict(symbol="diamond", size=8),
            hovertemplate="After review: %{y:.2f} cm³<extra></extra>"))
    # Scanner-screen chart: faint cyan grid, cyan mono numbers
    axis = dict(gridcolor="rgba(34,211,238,0.10)", zeroline=False, linecolor="rgba(34,211,238,0.35)", ticks="",
                tickfont=dict(family="JetBrains Mono, monospace", size=12, color="#67E8F9"),
                title_font=dict(size=13, color="#8FC9D3"))
    figure.update_layout(xaxis_title=x_title, yaxis_title="Volume (cm³)", height=340,
                         margin=dict(l=10, r=10, t=30, b=10),
                         font=dict(family="IBM Plex Sans, sans-serif", color="#D8F3F7"),
                         legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                                     font=dict(size=13, color="#A5F3FC")),
                         hovermode="x unified",
                         hoverlabel=dict(bgcolor="#06161E", bordercolor="#22D3EE",
                                         font=dict(family="IBM Plex Mono, monospace", size=12)),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    figure.update_xaxes(**axis)
    figure.update_yaxes(rangemode="tozero", **axis)
    st.plotly_chart(figure, key="timeline",
                    alt="Total tumour volume per scan for " + patient + ", ours and the expert's")

with right.card("Changes between scans",
                caption="Grew or shrank only if bigger than our error", key="anim-changes"):
    if len(patient_changes) == 0:
        st.info("This patient has only one test scan.")
    else:
        table = pd.DataFrame({
            "From → to": patient_changes["from_scan"].str[-2:] + " → " + patient_changes["to_scan"].str[-2:],
            "Months": patient_changes["months"],
            "Change %": patient_changes["our_change_pct"],
            "Our call": patient_changes["our_call"].str.capitalize(),
            "New": patient_changes["new_tumours"],
            "Gone": patient_changes["gone_tumours"],
            "Expert call": patient_changes["expert_call"].str.capitalize(),
        })
        call_columns = ["Our call", "Expert call"]
        if any(removed_tumours(s) for s in scan_ids):
            table.insert(3, "Reviewed", [change_after_review(a, b)[0].capitalize() for a, b in
                                             zip(patient_changes["from_scan"], patient_changes["to_scan"])])
            call_columns.append("Reviewed")
        # Colour the calls: red = worse, green = better, orange = can't tell
        def call_colour(value):
            return "color: " + TONES[CALL_COLOURS.get(str(value).split(" ")[0].lower(), "gray")] + "; font-weight: 500"
        table = table.style.map(call_colour, subset=call_columns).format(
            {"Months": "{:.1f}", "Change %": "{:+.1f}"}, na_rep="-")
        st.dataframe(table, hide_index=True, key="changes_table",
                     alt="Change calls between each pair of scans for " + patient)
        notes = patient_changes["note"].dropna()
        for note in notes:
            if note:
                st.caption(":material/info: " + note)


# --- Slice viewer + before / after ---
viewer, pair_col = st.columns([2, 3])

with viewer.card("Slice viewer",
                 caption="Teal = expert outline, orange = " + OUR_NAME + " outline", key="anim-viewer"):
    scan_id = st.segmented_control("Scan", scan_ids, default=scan_ids[-1], required=True,
                                   format_func=lambda s: "Scan " + s[-2:], key="viewer_scan_" + patient)
    numbers, images, experts, ours = load_scan(scan_id, MODE)
    ours = reviewed_mask(ours, removed_tumours(scan_id))
    # Start at the slice with the most tumour, so there is something to see
    best = int(np.argmax(experts.sum(axis=(1, 2)) + ours.sum(axis=(1, 2))))
    k = st.slider("Slice", 0, len(numbers) - 1, best, key="viewer_slice_" + scan_id,
                  format="%d", help="Slices from the bottom of the brain (left) to the top (right)")
    with st.container(horizontal=True):
        show_expert = st.toggle("Expert outline", value=True, key="show_expert")
        show_ours = st.toggle(OUR_NAME + " outline", value=True, key="show_ours")
    st.image(outlined_picture(images[k], experts[k], ours[k], show_expert, show_ours),
             caption=scan_id + ", slice " + str(numbers[k]), width="stretch",
             alt="MRI slice " + str(numbers[k]) + " of " + scan_id + " with tumour outlines")


# --- Before / after (right of the viewer) ---
with pair_col:
    if len(scan_ids) < 2:
        with st.card("Before and after", key="anim-pair"):
            st.info("This patient has only one test scan.")
    else:
        with st.card("Before and after",
                     caption="Two scans of the same patient at the same slice (the scans are aligned)",
                     key="anim-pair"):
            pairs = [(scan_ids[i], scan_ids[i + 1]) for i in range(len(scan_ids) - 1)]
            # The options are pair numbers (0, 1, 2); format_func shows them as "01 → 02"
            pair_number = st.segmented_control(
                "Pair", list(range(len(pairs))), default=len(pairs) - 1, required=True,
                format_func=lambda i: pairs[i][0][-2:] + " → " + pairs[i][1][-2:], key="pair_" + patient)
            pair = pairs[pair_number]
            before = load_scan(pair[0], MODE)
            after = load_scan(pair[1], MODE)
            common = sorted(set(before[0]) & set(after[0]))
            # Start at the slice where the two scans together have the most tumour
            totals = [before[3][before[0].index(n)].sum() + after[3][after[0].index(n)].sum() for n in common]
            number = st.select_slider("Slice", common, value=common[int(np.argmax(totals))],
                                      key="pair_slice_" + pair[0])
            columns = st.columns(2)
            for column, scan in zip(columns, [before, after]):
                numbers_s, images_s, experts_s, ours_s = scan
                i = numbers_s.index(number)
                name = pair[0] if scan is before else pair[1]
                ours_s = reviewed_mask(ours_s, removed_tumours(name))
                total_text = " cm³ after review" if removed_tumours(name) else " cm³ in total"
                column.image(outlined_picture(images_s[i], experts_s[i], ours_s[i], show_expert, show_ours),
                             caption=name + ": " + str(round(after_review(name), 2)) + total_text,
                             width="stretch", alt="Slice " + str(number) + " of " + name + " with tumour outlines")
            change = patient_changes[patient_changes["from_scan"] == pair[0]]
            if len(change) > 0:
                c = change.iloc[0]
                label = c["our_call"].capitalize()
                if not pd.isna(c["our_change_pct"]):
                    label = label + " ({:+.1f}%)".format(c["our_change_pct"])
                call, new_gone = c["our_call"], "New tumours: " + str(c["new_tumours"]) + " | gone: " + str(c["gone_tumours"])
                if removed_tumours(pair[0]) or removed_tumours(pair[1]):
                    call, label = change_after_review(pair[0], pair[1])
                    new_gone = "After doctor review. The model alone said: " + c["our_call"]
                with st.container(horizontal=True, vertical_alignment="center"):
                    # Coloured badge: red = worse, green = better, orange = can't tell
                    st.badge(label, color=CALL_COLOURS.get(call, "gray"))
                    st.caption(new_gone)


# --- PDF report (report.py): made only when the button is clicked ---
def patient_report():
    scans = []
    for s in scan_ids:
        numbers_r, images_r, _, mask_r = load_scan(s, MODE)
        scans.append({"name": s, "images": images_r, "mask": mask_r, "numbers": numbers_r,
                      "tumours": scan_table(s), "removed": removed_tumours(s), "checked": is_checked(s),
                      "model_cm3": float(patient_scans.set_index("scan").loc[s, "our_cm3"]),
                      "reviewed_cm3": after_review(s)})
    rows = []
    for c in patient_changes.itertuples():
        model = c.our_call.capitalize() + ("" if pd.isna(c.our_change_pct) else " ({:+.1f}%)".format(c.our_change_pct))
        rows.append([c.from_scan + " to " + c.to_scan[-2:], model, change_after_review(c.from_scan, c.to_scan)[1]])
    return build_report(("Made-up patient " if DEMO else "Patient ") + patient, scans, rows,
                        "A change must be bigger than " + str(change_threshold) + "% to count as grew or shrank.",
                        "Typical volume error of the model on test patients: " + str(error_pct) + "%. " + confidence_note())


with st.card("PDF report", caption="All scans of this patient, with the model's result and your review", key="anim-report"):
    not_checked = [s[-2:] for s in scan_ids if not is_checked(s)]
    if not_checked:
        st.caption("Not checked yet: scan " + ", ".join(not_checked) + ". The report will say so.")
    st.download_button("Download report", patient_report, file_name=patient + "_report.pdf", mime="application/pdf",
                       icon=":material/picture_as_pdf:", key="report_" + patient, type="primary")
