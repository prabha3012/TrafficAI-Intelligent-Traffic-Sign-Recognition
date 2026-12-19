
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from sklearn.utils.class_weight import compute_class_weight

# =====================================
# 1. Configuration
# =====================================

DATA_PATH = "dataset/processed"
MODEL_PATH = "models"
OUTPUT_PATH = "outputs/graphs"

IMG_SIZE = 32
NUM_CLASSES = 43
BATCH_SIZE = 64
EPOCHS = 20

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(OUTPUT_PATH, exist_ok=True)

print("TensorFlow version:", tf.__version__)

# =====================================
# 2. Load preprocessed dataset
# =====================================

print("\nLoading dataset...")

X_train = np.load(
    os.path.join(DATA_PATH, "X_train.npy")
)

X_val = np.load(
    os.path.join(DATA_PATH, "X_val.npy")
)

y_train = np.load(
    os.path.join(DATA_PATH, "y_train.npy")
)

y_val = np.load(
    os.path.join(DATA_PATH, "y_val.npy")
)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# =====================================
# 3. Calculate class weights
# =====================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("\nClass weights calculated.")

# =====================================
# 4. Build CNN architecture
# =====================================

model = models.Sequential([

    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    # First convolution block
    layers.Conv2D(
        32, (3, 3),
        padding="same",
        activation="relu"
    ),

    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Second convolution block
    layers.Conv2D(
        64, (3, 3),
        padding="same",
        activation="relu"
    ),

    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Third convolution block
    layers.Conv2D(
        128, (3, 3),
        padding="same",
        activation="relu"
    ),

    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Classification layers
    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.4),

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])

# =====================================
# 5. Compile model
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN MODEL SUMMARY")
model.summary()

# =====================================
# 6. Training callbacks
# =====================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    ),

    ModelCheckpoint(
        os.path.join(
            MODEL_PATH,
            "best_traffic_sign_model.keras"
        ),
        monitor="val_accuracy",
        save_best_only=True
    )
]

# =====================================
# 7. Train CNN model
# =====================================

print("\nStarting CNN training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# =====================================
# 8. Save final model
# =====================================

model.save(
    os.path.join(
        MODEL_PATH,
        "traffic_sign_model.keras"
    )
)

print("\nModel saved successfully!")

# =====================================
# 9. Save training history
# =====================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    "outputs/training_history.csv",
    index=False
)

# =====================================
# 10. Plot accuracy
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_PATH,
        "accuracy_curve.png"
    )
)

plt.show()

# =====================================
# 11. Plot loss
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_PATH,
        "loss_curve.png"
    )
)

plt.show()

print("\nCNN TRAINING COMPLETED!")
print("Best validation accuracy:",
      max(history.history["val_accuracy"]))
