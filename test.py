# test.py
# Phase 4: the final exam for the U-Net.
# We run the trained model on TEST patients (never seen in training)
# and compare its tumour maps with the expert masks.
#
# Two kinds of scores:
#   1. Pixel scores (Dice, IoU, precision, recall): how well do the outlines overlap?
#   2. Tumour scores (found vs missed): did we find each separate tumour at all?
#      This matters most for small brain metastases.

import os
import glob
import csv
import numpy as np
from slice_stack import model_input
from PIL import Image
from skimage.measure import label
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")          # draw pictures to files, without opening windows
import matplotlib.pyplot as plt

TEST_FOLDER = "data/slices/test"
MODEL_FOLDER = "models"
RESULTS_FOLDER = "results"
THRESHOLD = 0.5                # model output above 0.5 = "tumour"


# --- Step 1: load the trained model ---
# Use the best model if it exists, otherwise the last one
model_path = os.path.join(MODEL_FOLDER, "best_model.keras")
if not os.path.exists(model_path):
    model_path = os.path.join(MODEL_FOLDER, "last_model.keras")
print("Using model:", model_path)
# compile=False: we only need the model to make guesses, not to train it more
model = keras.models.load_model(model_path, compile=False)


# --- Step 2: group the test slices by scan ---
# File names look like BMETS0001_02_116.png -> scan "BMETS0001_02", slice 116
image_paths = sorted(glob.glob(os.path.join(TEST_FOLDER, "images", "*.png")))
scans = {}
for path in image_paths:
    name = os.path.basename(path)          # BMETS0001_02_116.png
    scan_id = name.rsplit("_", 1)[0]       # BMETS0001_02 (cut off the last "_116")
    if scan_id not in scans:
        scans[scan_id] = []
    scans[scan_id].append(path)
print("Test scans:", len(scans))


def load_picture(path):
    return np.array(Image.open(path), dtype=np.float32) / 255.0


# --- Step 3: score functions ---
def pixel_scores(predicted, expert):
    # TP: tumour in both.  FP: we said tumour, expert said no (false alarm).
    # FN: expert said tumour, we said no (missed).
    tp = np.sum(predicted & expert)
    fp = np.sum(predicted & ~expert)
    fn = np.sum(~predicted & expert)
    # "if ... else" protects against dividing by 0. If a score cannot be
    # worked out (e.g. the model coloured nothing, so there is no precision),
    # we write nan ("not a number") instead of pretending it is perfect.
    nan = float("nan")
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else nan
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else nan
    return dice, iou, precision, recall


def size_group(n_voxels):
    # Rough size groups (one voxel here is about 1 mm wide)
    if n_voxels < 50:
        return "small"
    elif n_voxels < 500:
        return "medium"
    else:
        return "large"


# --- Step 4: run the model on every test scan ---
os.makedirs(RESULTS_FOLDER, exist_ok=True)
scan_rows = []
tumour_rows = []
all_predicted = []
all_expert = []
example = None     # one slice to draw at the end

for scan_id in sorted(scans):
    paths = scans[scan_id]

    # Stack this scan's slices back into a 3D block: (slices, 256, 256)
    images = np.stack([load_picture(p) for p in paths])
    experts = np.stack([load_picture(p.replace("images", "masks")) for p in paths]) > 0.5

    # The model wants (slices, 256, 256, channels): 1 slice (v1, v2) or 3 slices (v3), see slice_stack.py
    outputs = model.predict(model_input(images, model.input_shape[-1]), batch_size=8, verbose=0)
    predicted = outputs[..., 0] > THRESHOLD

    # 1) Pixel scores for this scan
    dice, iou, precision, recall = pixel_scores(predicted, experts)

    # 2) Tumour scores: label() gives every separate expert tumour its own number
    #    (1, 2, 3, ...), joining touching pixels across neighbouring slices too.
    tumour_map = label(experts)
    n_tumours = tumour_map.max()
    n_found = 0
    for t in range(1, n_tumours + 1):
        this_tumour = tumour_map == t
        size = int(this_tumour.sum())
        found = bool(np.any(predicted & this_tumour))   # did we colour ANY of it?
        if found:
            n_found = n_found + 1
        tumour_rows.append([scan_id, t, size, size_group(size), found])

    scan_rows.append([scan_id, round(dice, 3), round(iou, 3), round(precision, 3),
                      round(recall, 3), n_tumours, n_found])
    print(scan_id, "| Dice", round(dice, 3), "| tumours found", n_found, "of", n_tumours)

    all_predicted.append(predicted)
    all_expert.append(experts)

    # Remember the slice with the most expert tumour, to draw later
    tumour_per_slice = experts.sum(axis=(1, 2))
    best = int(np.argmax(tumour_per_slice))
    if example is None or tumour_per_slice[best] > example[3].sum():
        example = (scan_id, images[best], predicted[best], experts[best])


# --- Step 5: overall scores for all test scans together ---
all_predicted = np.concatenate(all_predicted)
all_expert = np.concatenate(all_expert)
dice, iou, precision, recall = pixel_scores(all_predicted, all_expert)
total_tumours = sum(row[5] for row in scan_rows)
total_found = sum(row[6] for row in scan_rows)

print()
print("=== OVERALL TEST RESULTS ===")
print("Dice:     ", round(dice, 3))
print("IoU:      ", round(iou, 3))
print("Precision:", round(precision, 3), " (of what we called tumour, how much really was)")
print("Recall:   ", round(recall, 3), " (of the real tumour, how much we found)")
print("Tumours found:", total_found, "of", total_tumours)

# Found vs missed for each size group
for group in ["small", "medium", "large"]:
    rows = [r for r in tumour_rows if r[3] == group]
    if len(rows) > 0:
        n_found = sum(1 for r in rows if r[4])
        print("  ", group, "tumours: found", n_found, "of", len(rows))


# --- Step 6: save the results as tables ---
with open(os.path.join(RESULTS_FOLDER, "test_scores.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["scan", "dice", "iou", "precision", "recall", "tumours", "found"])
    writer.writerows(scan_rows)
    writer.writerow(["ALL", round(dice, 3), round(iou, 3), round(precision, 3),
                     round(recall, 3), total_tumours, total_found])

with open(os.path.join(RESULTS_FOLDER, "test_tumours.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["scan", "tumour", "voxels", "size_group", "found"])
    writer.writerows(tumour_rows)

print("Tables saved in", RESULTS_FOLDER)


# --- Step 7: draw one example: MRI, expert outline, model outline ---
if example is not None:
    scan_id, image, pred, expert = example
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(scan_id + " MRI")
    axes[1].imshow(image, cmap="gray")
    if expert.sum() > 0:
        axes[1].contour(expert, levels=[0.5], colors="lime")
    axes[1].set_title("Expert tumour (green)")
    axes[2].imshow(image, cmap="gray")
    if pred.sum() > 0:
        axes[2].contour(pred, levels=[0.5], colors="red")
    axes[2].set_title("Model tumour (red)")
    for ax in axes:
        ax.axis("off")
    os.makedirs("outputs", exist_ok=True)
    plt.tight_layout()
    plt.savefig("outputs/test_example.png")
    print("Example picture saved to outputs/test_example.png")
