# slice_stack.py
# Version 3 of the U-Net looks at 3 slices at once: the slice below, the slice itself
# and the slice above (as 3 channels, like the red/green/blue of a colour photo).
# Why: on ONE slice a blood vessel cut across looks like a small round tumour.
# With its neighbours the model can see that a vessel runs on as a line, while a
# metastasis is a ball that starts and ends within a few slices.
#
# model_input() gives the model the right input for BOTH versions:
#   1 channel  (version 1 and 2): just the slice
#   3 channels (version 3):       slice below, slice, slice above

import numpy as np


def model_input(images, channels):
    # images: one scan's slices in order, shape (slices, 256, 256), values 0..1
    if channels == 1:
        return images[..., np.newaxis]
    # The first slice has no slice below it: we use itself again (same for the last slice)
    below = np.concatenate([images[:1], images[:-1]])
    above = np.concatenate([images[1:], images[-1:]])
    return np.stack([below, images, above], axis=-1)


def neighbour_paths(paths):
    # Same idea for file paths (used for training): for every slice picture of one scan,
    # the picture below and above it. paths must be one scan's slices in order.
    below = [paths[0]] + paths[:-1]
    above = paths[1:] + [paths[-1]]
    return below, above
