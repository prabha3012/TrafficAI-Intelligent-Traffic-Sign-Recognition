
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Dataset configuration
DATASET_PATH = "dataset/raw/GTSRB/Final_Training/Images"
OUTPUT_PATH = "dataset/processed"

IMG_SIZE = 32
NUM_CLASSES = 43

os.makedirs(OUTPUT_PATH, exist_ok=True)

images = []
labels = []

print("Starting image preprocessing...")

# Load all 43 classes
for class_id in tqdm(range(NUM_CLASSES)):

    class_path = os.path.join(
        DATASET_PATH, f"{class_id:05d}"
    )

    image_files = sorted([
        f for f in os.listdir(class_path)
        if f.lower().endswith(".ppm")
    ])

    for filename in image_files:

        image_path = os.path.join(class_path, filename)

        # Read and convert image
        image = Image.open(image_path).convert("RGB")

        # Resize image
        image = image.resize((IMG_SIZE, IMG_SIZE))

        images.append(np.array(image, dtype=np.uint8))
        labels.append(class_id)

# Convert to NumPy arrays
X = np.array(images, dtype=np.uint8)
y = np.array(labels, dtype=np.int64)

print("\nOriginal dataset shape:", X.shape)
print("Label shape:", y.shape)

# Split dataset using stratification
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Normalize pixel values
X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0

# Save processed data
np.save(os.path.join(OUTPUT_PATH, "X_train.npy"), X_train)
np.save(os.path.join(OUTPUT_PATH, "X_val.npy"), X_val)
np.save(os.path.join(OUTPUT_PATH, "y_train.npy"), y_train)
np.save(os.path.join(OUTPUT_PATH, "y_val.npy"), y_val)

print("\nPreprocessing completed successfully!")
print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)
print("Training labels:", y_train.shape)
print("Validation labels:", y_val.shape)

print("\nPixel value range:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())

print("\nProcessed data saved in:", OUTPUT_PATH)
