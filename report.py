# report.py
# Phase 8 (extra): a PDF report of one patient (or one uploaded scan), made with matplotlib.
# Page 1: summary, scans, changes, graph.  Next pages: per scan the tumour list + pictures.
# The report always says what the MODEL found and what is left AFTER the doctor's review.

import io
import textwrap
from datetime import date
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from skimage.segmentation import find_boundaries

from review import confidence_word, reviewed_mask

NOTE = ("Research prototype. Model result, NOT a diagnosis. A doctor must check every result. "
        "OncoTrack does not diagnose or recommend treatment.")
DARK, GREY, ORANGE, BLUE = "#0B2530", "#5B6B73", "#D9601A", "#0E7490"
ROWS_PER_PAGE = 22


def new_page(title, subtitle):
    page = Figure(figsize=(8.27, 11.69))        # A4 paper, in inches
    page.text(0.07, 0.955, "ONCOTRACK LITE", fontsize=9, color=BLUE, weight="bold")
    page.text(0.07, 0.925, title, fontsize=17, color=DARK, weight="bold")
    page.text(0.07, 0.905, subtitle, fontsize=9, color=GREY)
    page.text(0.07, 0.03, NOTE, fontsize=6.8, color=GREY)
    return page


def draw_table(page, box, headers, rows, widths):
    ax = page.add_axes(box)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, colWidths=widths, loc="upper left", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#D5DEE2")
        if r == 0:
            cell.set_facecolor(DARK)
            cell.set_text_props(color="white", weight="bold")


def build_report(title, scans, changes, rule_text, volume_note):
    # scans: list of dicts: name, images, mask, numbers, tumours, removed, checked,
    #        model_cm3, reviewed_cm3
    # changes: list of [from -> to, model text, after review text]
    pdf_file = io.BytesIO()
    made = "Made on " + date.today().strftime("%d %B %Y")
    with PdfPages(pdf_file) as pdf:
        # --- Page 1: summary ---
        page = new_page(title, made)
        checked = sum(s["checked"] for s in scans)
        status = ("Doctor review: all scans checked" if checked == len(scans)
                  else "Doctor review: NOT complete (" + str(checked) + " of " + str(len(scans)) + " scans checked)")
        page.text(0.07, 0.875, status, fontsize=10, weight="bold", color=BLUE if checked == len(scans) else ORANGE)
        page.text(0.07, 0.845, "Scans", fontsize=12, weight="bold", color=DARK)
        rows = [[s["name"], str(len(s["tumours"])), "{:.2f}".format(s["model_cm3"]),
                 str(len(s["tumours"]) - len(s["removed"])), "{:.2f}".format(s["reviewed_cm3"]),
                 "Yes" if s["checked"] else "No"] for s in scans]
        draw_table(page, [0.07, 0.68, 0.86, 0.155],
                   ["Scan", "Model: tumours", "Model: cm³", "After review", "After review: cm³", "Checked"],
                   rows, [0.30, 0.15, 0.13, 0.14, 0.17, 0.11])
        if changes:
            page.text(0.07, 0.655, "Changes between scans", fontsize=12, weight="bold", color=DARK)
            draw_table(page, [0.07, 0.50, 0.86, 0.145], ["Scans", "Model", "After review"], changes,
                       [0.34, 0.33, 0.33])
            page.text(0.07, 0.50, rule_text, fontsize=7.5, color=GREY)
        if len(scans) > 1:
            ax = page.add_axes([0.12, 0.17, 0.78, 0.28])
            x = np.arange(1, len(scans) + 1)
            ax.plot(x, [s["model_cm3"] for s in scans], "o--", color=ORANGE, label="Model")
            ax.plot(x, [s["reviewed_cm3"] for s in scans], "o-", color=BLUE, label="After review")
            ax.set_xticks(x, ["Scan " + str(i) for i in x])
            ax.set_ylabel("Total tumour volume (cm³)", fontsize=8)
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=8, frameon=False)
        page.text(0.07, 0.075, textwrap.fill(volume_note, 120), fontsize=7.5, color=GREY)
        pdf.savefig(page)

        # --- One or more pages per scan: tumour list, then pictures of the biggest kept tumours ---
        for s in scans:
            tumours = s["tumours"].sort_values("volume_cm3", ascending=False)
            rows = [["T" + str(t.tumour), "{:.3f}".format(t.volume_cm3), "{:.1f}".format(t.diameter_mm),
                     confidence_word(t.confidence), str(t.slice), t.location,
                     "Removed" if t.tumour in s["removed"] else "Kept" if s["checked"] else "Not checked"]
                    for t in tumours.itertuples()]
            parts = [rows[i:i + ROWS_PER_PAGE] for i in range(0, len(rows), ROWS_PER_PAGE)] or [[]]
            for number, part in enumerate(parts, start=1):
                extra = "" if len(parts) == 1 else " (list " + str(number) + " of " + str(len(parts)) + ")"
                page = new_page(s["name"] + extra, "Tumours found by the model, biggest first")
                if part:
                    draw_table(page, [0.07, 0.37, 0.86, 0.52],
                               ["Tumour", "cm³", "Width mm", "Confidence", "Slice", "Location", "Doctor"],
                               part, [0.10, 0.10, 0.12, 0.14, 0.09, 0.28, 0.17])
                else:
                    page.text(0.07, 0.86, "The model found no tumour on this scan.", fontsize=10, color=DARK)
                if number == len(parts):
                    # Pictures go right under the table (one table row is about 0.02 of the page)
                    draw_pictures(page, s, tumours, max(0.85 - 0.02 * (len(part) + 1) - 0.25, 0.09))
                pdf.savefig(page)
    return pdf_file.getvalue()


def draw_pictures(page, scan, tumours, bottom):
    kept = tumours[~tumours["tumour"].isin(scan["removed"])]
    mask = reviewed_mask(scan["mask"], scan["removed"])
    shown = []
    for t in kept.itertuples():         # up to 3 different slices, biggest tumours first
        k = scan["numbers"].index(int(t.slice))
        if k not in shown and len(shown) < 3:
            shown.append(k)
            ax = page.add_axes([0.07 + 0.295 * (len(shown) - 1), bottom, 0.27, 0.22])
            picture = np.stack([scan["images"][k]] * 3, axis=-1).astype(np.uint8)
            picture[find_boundaries(mask[k], mode="inner")] = [251, 146, 60]
            ax.imshow(picture)
            rows, columns = np.nonzero(scan["images"].max(axis=0) > 5)      # cut off the empty black border
            ax.set_xlim(columns.min() - 4, columns.max() + 4)
            ax.set_ylim(rows.max() + 4, rows.min() - 4)
            ax.set_title("Slice " + str(t.slice) + " (T" + str(t.tumour) + ")", fontsize=8, color=DARK)
            ax.axis("off")
