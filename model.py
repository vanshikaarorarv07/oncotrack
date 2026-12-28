# model.py
# Phase 3: the U-Net, built with Keras.
# Left side (going down): shrinks the slice to understand WHAT is there.
# Right side (going up): grows it back to mark WHERE the tumour is.
# Skip connections: copy fine detail from the left side straight across to the right.
#
# In:  one slice,     shape (256, 256, 1)   (version 3: 3 slices, shape (256, 256, 3))
# Out: one map,       shape (256, 256, 1), each pixel 0..1 = "how sure it is tumour"

from tensorflow import keras
from tensorflow.keras import layers


def double_conv(x, filters):
    # The basic building block, used at every level of the U:
    # two 3x3 convolutions, each followed by BatchNormalization and ReLU.
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def build_unet(size=256, channels=1):
    inputs = keras.Input(shape=(size, size, channels))

    # --- Left side: going down (keep d1..d4 for the skip connections) ---
    d1 = double_conv(inputs, 32)                        # 256 x 256
    d2 = double_conv(layers.MaxPooling2D(2)(d1), 64)    # 128 x 128
    d3 = double_conv(layers.MaxPooling2D(2)(d2), 128)   # 64 x 64
    d4 = double_conv(layers.MaxPooling2D(2)(d3), 256)   # 32 x 32

    # --- Bottom of the U ---
    b = double_conv(layers.MaxPooling2D(2)(d4), 512)    # 16 x 16

    # --- Right side: going up ---
    # Conv2DTranspose doubles the size; Concatenate glues on the skip connection
    u4 = layers.Conv2DTranspose(256, 2, strides=2)(b)                 # 32 x 32
    u4 = double_conv(layers.Concatenate()([u4, d4]), 256)
    u3 = layers.Conv2DTranspose(128, 2, strides=2)(u4)                # 64 x 64
    u3 = double_conv(layers.Concatenate()([u3, d3]), 128)
    u2 = layers.Conv2DTranspose(64, 2, strides=2)(u3)                 # 128 x 128
    u2 = double_conv(layers.Concatenate()([u2, d2]), 64)
    u1 = layers.Conv2DTranspose(32, 2, strides=2)(u2)                 # 256 x 256
    u1 = double_conv(layers.Concatenate()([u1, d1]), 32)

    # --- Final layer: one number per pixel, squeezed to 0..1 by sigmoid ---
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(u1)

    return keras.Model(inputs, outputs, name="unet")


# Quick check: "python model.py"
if __name__ == "__main__":
    import numpy as np
    model = build_unet()
    fake_batch = np.zeros((2, 256, 256, 1), dtype="float32")   # 2 empty slices
    output = model.predict(fake_batch, verbose=0)
    print("Input shape: ", fake_batch.shape)
    print("Output shape:", output.shape)
    print("Number of weights the model will learn:", model.count_params())
