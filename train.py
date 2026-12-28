# train.py
# Phase 3: teach the U-Net.
# model.fit() repeats this loop for us, batch after batch:
#   1. GUESS:   the model draws a tumour map for a batch of slices
#   2. MEASURE: the loss says how wrong the guess was (compared with the expert mask)
#   3. IMPROVE: the optimiser nudges all weights a little to be less wrong
# One pass through all training slices = one EPOCH.
#
# Run on your laptop:   python train.py        (or "python train.py 1" for 1 epoch)
# Run on Kaggle:        python train.py   (it finds the data in /kaggle/input by itself)

import os
import sys
import glob
import tensorflow as tf
from tensorflow import keras

from dataset import make_dataset, make_balanced_dataset, CHANNELS
from model import build_unet

# --- Settings ---
DATA_FOLDER = "data/slices"     # on your laptop
MODEL_FOLDER = "models"

# On Kaggle, uploaded data lives somewhere inside /kaggle/input.
# Look for the folder that holds "train/images" so we don't have to type the path.
if os.path.exists("/kaggle/input"):
    found = glob.glob("/kaggle/input/**/train/images", recursive=True)
    if len(found) > 0:
        DATA_FOLDER = os.path.dirname(os.path.dirname(found[0]))
print("Data folder:", DATA_FOLDER)
BATCH_SIZE = 8                  # slices per batch
LEARNING_RATE = 0.0001          # how big each "nudge" to the weights is
# (0.001 was too big: in the first run the model jumped to "never tumour" after epoch 2)
EPOCHS = 30                     # how many times to go through all training slices

# "python train.py 2" means: train for 2 epochs instead of 30
if len(sys.argv) > 1:
    EPOCHS = int(sys.argv[1])

print("GPU found:", len(tf.config.list_physical_devices("GPU")) > 0)


# --- Score: Dice over the WHOLE epoch ---
# Our first version scored each batch on its own and gave a batch with no
# tumour a perfect 1 if the model found nothing. Half the validation batches
# have no tumour, so a model that NEVER finds tumour still scored 0.52 (fake!).
# This version adds up the overlap of all slices first, then divides once,
# so only real tumour pixels count.
class DiceScore(keras.metrics.Metric):
    def __init__(self, name="dice_score", **kwargs):
        super().__init__(name=name, **kwargs)
        self.overlap = self.add_weight(name="overlap", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, masks, predictions, sample_weight=None):
        # Above 0.5 = we call it tumour
        predicted = tf.cast(predictions > 0.5, tf.float32)
        self.overlap.assign_add(tf.reduce_sum(predicted * masks))
        self.total.assign_add(tf.reduce_sum(predicted) + tf.reduce_sum(masks))

    def result(self):
        return 2 * self.overlap / (self.total + 1e-7)

    def reset_state(self):
        self.overlap.assign(0.0)
        self.total.assign(0.0)


# --- Loss: how wrong is the guess? (BCE + Dice, as in the plan) ---


def dice_loss(masks, predictions):
    # Same idea, but "soft" (no 0.5 cut-off),
    # because the model can only learn from smooth numbers.
    overlap = tf.reduce_sum(predictions * masks)
    total = tf.reduce_sum(predictions) + tf.reduce_sum(masks)
    return 1 - (2 * overlap + 1) / (total + 1)


bce = keras.losses.BinaryCrossentropy()     # checks every pixel: tumour or not?


def tversky_loss(masks, predictions):
    # Version 2. Dice counts both mistakes the same:
    #   false alarm = we say tumour, the expert says no
    #   miss        = the expert says tumour, we say no
    # Our first model played safe: it drew tumours far too small (volumes ~60% too low).
    # Tversky makes a MISS cost more (0.7) than a FALSE ALARM (0.3), so the model
    # dares to draw bigger. Extra false alarms are OK: false_alarm_check.py removes many.
    overlap = tf.reduce_sum(predictions * masks)
    false_alarm = tf.reduce_sum(predictions * (1 - masks))
    miss = tf.reduce_sum((1 - predictions) * masks)
    return 1 - (overlap + 1) / (overlap + 0.3 * false_alarm + 0.7 * miss + 1)


def total_loss(masks, predictions):
    # BCE looks at each pixel; Tversky looks at the overlap of the whole tumour
    # (version 1 used dice_loss here).
    return bce(masks, predictions) + tversky_loss(masks, predictions)


# --- Data ---
# Training: half tumour slices, half empty (see dataset.py)
train_data, steps_per_epoch = make_balanced_dataset(os.path.join(DATA_FOLDER, "train"),
                                                    batch_size=BATCH_SIZE)
# Validation: ALL val slices in their real mix, so the score is honest
val_data, n_val = make_dataset(os.path.join(DATA_FOLDER, "val"),
                               batch_size=BATCH_SIZE)
print("Batches per epoch:", steps_per_epoch, "| Validation slices:", n_val)

# --- Model ---
model = build_unet(channels=CHANNELS)
print("Slices the model sees at once:", CHANNELS)
# clipnorm=1.0: never let one batch push the weights too far (stops sudden jumps)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0),
              loss=total_loss,
              metrics=[DiceScore()])

os.makedirs(MODEL_FOLDER, exist_ok=True)

# --- Callbacks: extra jobs Keras does after every epoch ---
if n_val > 0:
    # Keep the BEST model on validation (not just the last one,
    # because later epochs can overfit = memorise the training slices)
    save_model = keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_FOLDER, "best_model.keras"),
        monitor="val_dice_score", mode="max", save_best_only=True, verbose=1)
else:
    print("WARNING: no validation slices yet (download more patients).")
    print("         The model will be saved after every epoch instead of 'best'.")
    save_model = keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_FOLDER, "last_model.keras"))

# Save the numbers of every epoch, so we can draw the loss curve later
save_history = keras.callbacks.CSVLogger(os.path.join(MODEL_FOLDER, "history.csv"))

# --- Train! ---
# If the validation score stops improving for 3 epochs, halve the learning rate
slow_down = keras.callbacks.ReduceLROnPlateau(monitor="val_dice_score", mode="max",
                                              factor=0.5, patience=3, verbose=1)

model.fit(train_data,
          steps_per_epoch=steps_per_epoch,
          validation_data=val_data,
          epochs=EPOCHS,
          callbacks=[save_model, save_history, slow_down])

print("Training finished. Models and history are in", MODEL_FOLDER)
