
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from PIL import Image
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================================
# 1. Configuration
# =========================================

TEST_IMAGE_PATH = (
    "dataset/raw/GTSRB_Final_Test_Images/"
    "GTSRB/Final_Test/Images"
)

GROUND_TRUTH_PATH = (
    "dataset/raw/GTSRB_Final_Test_GT/GT-final_test.csv"
)

MODEL_PATH = "models/best_traffic_sign_model.keras"

OUTPUT_PATH = "outputs/evaluation"

IMG_SIZE = 32
NUM_CLASSES = 43
BATCH_SIZE = 64

os.makedirs(OUTPUT_PATH, exist_ok=True)

# =========================================
# 2. Load trained CNN model
# =========================================

print("Loading trained CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# =========================================
# 3. Load ground-truth labels
# =========================================

print("\nLoading test ground-truth CSV...")

df = pd.read_csv(GROUND_TRUTH_PATH, sep=";")

print("CSV columns:", df.columns.tolist())
print("Total test records:", len(df))

# =========================================
# 4. Load and preprocess test images
# =========================================

X_test = []
y_test = []

print("\nLoading test images...")

for _, row in tqdm(df.iterrows(), total=len(df)):

    image_path = os.path.join(
        TEST_IMAGE_PATH,
        row["Filename"]
    )

    image = Image.open(image_path).convert("RGB")

    image = image.resize((IMG_SIZE, IMG_SIZE))

    X_test.append(
        np.array(image, dtype=np.uint8)
    )

    y_test.append(int(row["ClassId"]))

X_test = np.array(X_test, dtype=np.float32) / 255.0
y_test = np.array(y_test, dtype=np.int64)

print("\nTest image shape:", X_test.shape)
print("Test label shape:", y_test.shape)

# =========================================
# 5. Predict test images
# =========================================

print("\nPredicting traffic sign classes...")

probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

y_pred = np.argmax(probabilities, axis=1)

# =========================================
# 6. Calculate accuracy
# =========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print("TEST DATASET EVALUATION RESULTS")
print("================================")

print(f"Test Accuracy: {accuracy * 100:.2f}%")

# =========================================
# 7. Classification report
# =========================================

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    zero_division=0
))

report_df.to_csv(
    os.path.join(OUTPUT_PATH, "classification_report.csv")
)

# =========================================
# 8. Confusion matrix
# =========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

plt.figure(figsize=(18, 15))

sns.heatmap(
    cm,
    cmap="Blues",
    annot=False,
    xticklabels=range(NUM_CLASSES),
    yticklabels=range(NUM_CLASSES)
)

plt.title("Traffic Sign Recognition Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "confusion_matrix.png"),
    dpi=300
)

plt.show()

# =========================================
# 9. Identify incorrect predictions
# =========================================

incorrect_indices = np.where(y_test != y_pred)[0]

print("\nIncorrect Predictions:", len(incorrect_indices))
print("Correct Predictions:", len(y_test) - len(incorrect_indices))

# =========================================
# 10. Visualize sample predictions
# =========================================

fig, axes = plt.subplots(3, 4, figsize=(14, 10))

sample_indices = np.linspace(
    0, len(y_test) - 1, 12, dtype=int
)

for ax, idx in zip(axes.flat, sample_indices):

    image = X_test[idx]

    actual = y_test[idx]
    predicted = y_pred[idx]

    ax.imshow(image)

    color = "green" if actual == predicted else "red"

    ax.set_title(
        f"Actual: {actual}\nPredicted: {predicted}",
        color=color
    )

    ax.axis("off")

plt.suptitle("Traffic Sign Prediction Results")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "prediction_samples.png"),
    dpi=300
)

plt.show()

# =========================================
# 11. Save evaluation results
# =========================================

results = pd.DataFrame({
    "Actual_Class": y_test,
    "Predicted_Class": y_pred,
    "Confidence": np.max(probabilities, axis=1)
})

results.to_csv(
    os.path.join(OUTPUT_PATH, "test_predictions.csv"),
    index=False
)

print("\n================================")
print("EVALUATION COMPLETED!")
print("Test Accuracy:", f"{accuracy * 100:.2f}%")
print("Results saved in:", OUTPUT_PATH)
print("================================")
