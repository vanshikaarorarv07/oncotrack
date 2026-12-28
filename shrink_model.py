# shrink_model.py
# Saves a small copy of the trained U-Net for the dashboard: models/unet_app.keras.
#
# The training file (93 MB) also holds the optimiser's memory, which is only needed to go on
# training. Without it the model is 31 MB and gives exactly the same answers.

import numpy as np
from tensorflow import keras

big = keras.models.load_model("models/best_model.keras", compile=False)
big.save("models/unet_app.keras")

# Check: same picture in, same answer out
small = keras.models.load_model("models/unet_app.keras", compile=False)
picture = np.random.default_rng(0).random((2,) + big.input_shape[1:], dtype=np.float32)
assert np.array_equal(big.predict(picture, verbose=0), small.predict(picture, verbose=0))
print("Saved models/unet_app.keras. It gives the same answers as the big model.")
