# dataset.py
# Phase 3: turn the slice pictures into batches TensorFlow can train on.
# We use tf.data: a "conveyor belt" that reads pictures from disk,
# prepares them, and hands them to the model in batches.

import os
import glob
import tensorflow as tf
from tensorflow import keras


def find_slices(split_folder):
    # Find every slice picture and its mask (same file name, other folder)
    image_paths = sorted(glob.glob(os.path.join(split_folder, "images", "*.png")))
    mask_paths = []
    for path in image_paths:
        mask_paths.append(os.path.join(split_folder, "masks", os.path.basename(path)))
    return image_paths, mask_paths


def load_pair(image_path, mask_path):
    # Open one slice and its mask as grids of numbers 0..255
    image = tf.image.decode_png(tf.io.read_file(image_path), channels=1)
    mask = tf.image.decode_png(tf.io.read_file(mask_path), channels=1)

    # Image: 0..255 -> 0..1.  Mask: white (255) -> 1, black (0) -> 0
    image = tf.cast(image, tf.float32) / 255.0
    mask = tf.cast(mask > 127, tf.float32)
    # Shape is now (256, 256, 1) = height, width, 1 channel (black and white)
    return image, mask


def random_flip(image, mask):
    # Mirror left-right half of the time (image AND mask together, so they still match).
    # A mirrored brain is still a real-looking brain: free extra examples.
    if tf.random.uniform(()) < 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)
    return image, mask


# Turns a picture by a small random angle (up to about 18 degrees either way).
# "nearest" keeps the mask as clean 0s and 1s (no half-grey edge pixels).
rotate = keras.layers.RandomRotation(0.05, fill_mode="constant", interpolation="nearest")


def random_variety(image, mask):
    # Version 2: more variety, so the model memorises the training slices less
    # (first run: training Dice 0.90 but validation only 0.58).
    # 1. Small turn: image and mask glued together as 2 channels, so they turn the same way
    both = rotate(tf.concat([image, mask], axis=-1), training=True)
    image, mask = both[..., :1], both[..., 1:]
    # 2. Scanners differ a little in brightness and contrast
    image = image * tf.random.uniform((), 0.9, 1.1) + tf.random.uniform((), -0.05, 0.05)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, mask


def make_dataset(split_folder, batch_size=8, flip=False, shuffle=False):
    # Build the conveyor belt for one split (train, val or test)
    image_paths, mask_paths = find_slices(split_folder)
    if len(image_paths) == 0:
        return None, 0

    data = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    if shuffle:
        data = data.shuffle(len(image_paths))   # new random order every epoch
    data = data.map(load_pair)                   # open each picture
    if flip:
        data = data.map(random_flip)             # mirror some (training only)
    data = data.batch(batch_size)                # pack slices into batches
    data = data.prefetch(tf.data.AUTOTUNE)       # prepare the next batch while the model works
    return data, len(image_paths)


def has_tumour(mask_path):
    # True if the mask has at least one white (tumour) pixel
    mask = tf.image.decode_png(tf.io.read_file(mask_path), channels=1)
    return bool(tf.reduce_max(mask) > 127)


def make_balanced_dataset(split_folder, batch_size=8):
    # For TRAINING. Only about 1 in 4 slices has any tumour, and tumour is
    # less than 0.1% of all pixels. Shown slices in their normal mix, the model
    # learns the lazy answer "never tumour" (this happened in our first run).
    # So every batch here is about half slices WITH tumour, half WITHOUT.
    image_paths, mask_paths = find_slices(split_folder)
    if len(image_paths) == 0:
        return None, 0

    tumour_pairs = ([], [])
    empty_pairs = ([], [])
    for image_path, mask_path in zip(image_paths, mask_paths):
        if has_tumour(mask_path):
            tumour_pairs[0].append(image_path)
            tumour_pairs[1].append(mask_path)
        else:
            empty_pairs[0].append(image_path)
            empty_pairs[1].append(mask_path)
    print("Training slices with tumour:", len(tumour_pairs[0]),
          "| without:", len(empty_pairs[0]))

    # Two endless, shuffled belts: one with tumour slices, one without
    tumour = tf.data.Dataset.from_tensor_slices(tumour_pairs).shuffle(len(tumour_pairs[0])).repeat()
    empty = tf.data.Dataset.from_tensor_slices(empty_pairs).shuffle(len(empty_pairs[0])).repeat()

    # Take from each belt 50/50
    data = tf.data.Dataset.sample_from_datasets([tumour, empty], weights=[0.5, 0.5])
    data = data.map(load_pair).map(random_flip).map(random_variety)
    data = data.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # The belt never ends, so we say how many batches make one epoch:
    # enough to see every tumour slice about once
    steps_per_epoch = (2 * len(tumour_pairs[0])) // batch_size
    return data, steps_per_epoch


# Quick check: "python dataset.py" (does not run when train.py imports this file)
if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        data, count = make_dataset(os.path.join("data", "slices", split))
        print(split, "slices:", count)

    data, count = make_dataset(os.path.join("data", "slices", "train"), batch_size=8)
    if data is not None:
        for images, masks in data.take(1):       # look at the first batch only
            print("One batch of images:", tuple(images.shape),
                  "values", round(float(tf.reduce_min(images)), 2), "to", round(float(tf.reduce_max(images)), 2))
            print("One batch of masks: ", tuple(masks.shape),
                  "values", sorted(set(masks.numpy().flatten().tolist())))
