"""
train_model.py
--------------
Trains a CNN on the MNIST dataset and saves the model to
model/mnist_cnn_model.h5

Run this ONCE before starting the Flask app:
    python model/train_model.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── Reproducibility ──────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)

# ── Load & pre-process MNIST ──────────────────────────────────────────────────
print("[INFO] Loading MNIST dataset …")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Reshape to (N, 28, 28, 1) and normalise to [0, 1]
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test  = x_test .reshape(-1, 28, 28, 1).astype("float32") / 255.0

# One-hot encode labels
y_train = keras.utils.to_categorical(y_train, 10)
y_test  = keras.utils.to_categorical(y_test,  10)

print(f"[INFO] Training samples : {len(x_train)}")
print(f"[INFO] Test     samples : {len(x_test)}")

# ── Build CNN ─────────────────────────────────────────────────────────────────
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    # Block 1
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Block 2
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Classifier head
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
], name="mnist_cnn")

model.summary()

# ── Compile ───────────────────────────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# ── Callbacks ─────────────────────────────────────────────────────────────────
callbacks = [
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                      patience=3, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                  restore_best_weights=True, verbose=1),
]

# ── Train ─────────────────────────────────────────────────────────────────────
print("\n[INFO] Training …")
history = model.fit(
    x_train, y_train,
    epochs=20,
    batch_size=128,
    validation_split=0.1,
    callbacks=callbacks,
    verbose=1,
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n[INFO] Test accuracy : {acc * 100:.2f}%")
print(f"[INFO] Test loss     : {loss:.4f}")

# ── Save ──────────────────────────────────────────────────────────────────────
save_path = os.path.join(os.path.dirname(__file__), "mnist_cnn_model.keras")
model.save(save_path)
print(f"\n[SUCCESS] Model saved ->  {save_path}")
