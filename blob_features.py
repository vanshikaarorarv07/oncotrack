# blob_features.py
# The numbers (features) we measure for every blob the U-Net draws.
# The false alarm checker uses them to tell real tumours from false alarms.
# Used by false_alarm_check.py (learning) and analyse_upload.py (uploaded scans),
# so both measure blobs in exactly the same way.
#
# First version (6 features): size, slices, fill, brightness, mean + max confidence.
# Added later, because tiny false spots made our tumour COUNT far too high:
#   elongation : long and thin (like a blood vessel) or round (like a metastasis)?
#   edge_mm    : how deep inside the brain? Spots right on the edge are often bright
#                skin/vessels left over from skull-stripping
#   contrast   : how much brighter than the tissue right around it? Metastases light up
#                on contrast MRI; noise is only a little brighter than its surroundings

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, distance_transform_edt
from skimage.measure import regionprops

FEATURES = ["voxels", "n_slices", "fill", "brightness", "mean_confidence", "max_confidence",
            "elongation", "edge_mm", "contrast"]


def blob_features(images, confidence, blob_map):
    # images, confidence: (slices, 256, 256) numbers 0..1; blob_map: every blob has its own number
    # One pixel is about 1 mm (make_slices.py), so pixel distances are roughly mm
    brain = images > 0.02
    # Distance of every pixel to the brain's edge. We cut off the black border first (5x faster, same numbers)
    rows, columns = np.nonzero(brain.any(axis=0))
    box = (slice(None), slice(max(rows.min() - 1, 0), rows.max() + 2),
           slice(max(columns.min() - 1, 0), columns.max() + 2))
    depth = np.zeros(brain.shape, dtype=np.float32)
    depth[box] = distance_transform_edt(brain[box])
    rows = []
    for region in regionprops(blob_map):
        z, y, x = region.coords.T
        voxels = len(z)
        box = (z.max() - z.min() + 1) * (y.max() - y.min() + 1) * (x.max() - x.min() + 1)

        # Elongation: longest / shortest spread of the blob (1 = round, big = long and thin)
        spreads = np.sqrt(np.maximum(region.inertia_tensor_eigvals, 0)) if voxels > 1 else [1, 1]
        elongation = (max(spreads) + 0.5) / (min(spreads) + 0.5)

        # Contrast: blob brightness minus a 2-pixel ring around it (only in a small box, for speed)
        z0, y0, x0, z1, y1, x1 = region.bbox
        z0, y0, x0 = max(z0 - 2, 0), max(y0 - 2, 0), max(x0 - 2, 0)
        cut = (slice(z0, z1 + 2), slice(y0, y1 + 2), slice(x0, x1 + 2))
        inside = blob_map[cut] == region.label
        ring = binary_dilation(inside, iterations=2) & ~inside & brain[cut]
        around = images[cut][ring].mean() if ring.any() else 0.0

        rows.append({
            "blob": region.label,
            "voxels": voxels,                               # size
            "n_slices": len(np.unique(z)),                  # how many slices it spans
            "fill": voxels / box,                           # 1 = fills its box, low = thin/stringy
            "brightness": images[z, y, x].mean(),           # tumours glow bright on t1c
            "mean_confidence": confidence[z, y, x].mean(),  # how sure the U-Net was
            "max_confidence": confidence[z, y, x].max(),
            "elongation": elongation,
            "edge_mm": depth[z, y, x].max(),
            "contrast": images[z, y, x].mean() - around,
        })
    return pd.DataFrame(rows, columns=["blob"] + FEATURES)
