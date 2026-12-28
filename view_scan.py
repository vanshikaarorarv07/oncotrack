

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os

mri_path = "data/raw/BMETS0001_01-t1c.nii.gz"
mask_path = "data/raw/BMETS0001_01-seg.nii.gz"

mri_file = nib.load(mri_path)
mask_file = nib.load(mask_path)


mri = mri_file.get_fdata()
mask = mask_file.get_fdata()


print("MRI shape: ", mri.shape)
print("Mask shape:", mask.shape)


voxel_size = mri_file.header.get_zooms()
print("Voxel size (mm):", voxel_size)


# --- Piece 2: which labels are in the mask, and where is the tumour? ---

# List every label in the mask, and how many voxels have each one
labels, counts = np.unique(mask, return_counts=True)
print("Labels in mask: ", labels)
print("Voxels per label:", counts)

# For us, tumour = label 1 (core) or label 3 (enhancing tumour)
tumour = (mask == 1) | (mask == 3)
print("Total tumour voxels:", tumour.sum())

# Go through the slices one by one and find the one with the most tumour
best_slice = 0
most_tumour = 0
for i in range(mask.shape[2]):
    count = tumour[:, :, i].sum()
    if count > most_tumour:
        most_tumour = count
        best_slice = i

if most_tumour == 0:
    print("No tumour in this scan (maybe a normal first scan)")
else:
    print("Slice with most tumour:", best_slice, "with", most_tumour, "tumour voxels")


# --- Piece 3: draw the slice, the mask, and the outline on top ---

# Cut out the chosen slice from each 3D grid
mri_slice = mri[:, :, best_slice]
mask_slice = mask[:, :, best_slice]
tumour_slice = tumour[:, :, best_slice]

# One window with 3 pictures side by side
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Picture 1: the MRI in black and white
# (.T and origin="lower" turn the slice so the head is the right way up)
axes[0].imshow(mri_slice.T, cmap="gray", origin="lower")
axes[0].set_title("MRI (t1c), slice " + str(best_slice))

# Picture 2: the expert mask, each label in its own colour
axes[1].imshow(mask_slice.T, cmap="jet", origin="lower", vmin=0, vmax=4)
axes[1].set_title("Expert mask (labels 0-4)")

# Picture 3: the MRI with a red line around the tumour
axes[2].imshow(mri_slice.T, cmap="gray", origin="lower")
if tumour_slice.sum() > 0:
    axes[2].contour(tumour_slice.T, levels=[0.5], colors="red", origin="lower")
axes[2].set_title("MRI + tumour outline (labels 1 and 3)")

# Hide the number ticks around each picture
for ax in axes:
    ax.axis("off")

# Save the picture to a file, then show it on screen
os.makedirs("outputs", exist_ok=True)
plt.tight_layout()
plt.savefig("outputs/view_scan.png")
print("Picture saved to outputs/view_scan.png")
plt.show()
