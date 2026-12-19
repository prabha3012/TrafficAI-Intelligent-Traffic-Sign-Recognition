
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

# -----------------------------------
# 1. Dataset path
# -----------------------------------

DATASET_PATH = "dataset/raw/GTSRB/Final_Training/Images"

OUTPUT_PATH = "outputs/graphs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# -----------------------------------
# 2. Identify traffic sign classes
# -----------------------------------

class_folders = sorted([
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
])

print("Total Traffic Sign Classes:", len(class_folders))

# -----------------------------------
# 3. Count images in each class
# -----------------------------------

class_data = []

print("\nAnalyzing traffic sign images...")

for class_id in tqdm(class_folders):

    class_path = os.path.join(DATASET_PATH, class_id)

    images = [
        file for file in os.listdir(class_path)
        if file.lower().endswith(".ppm")
    ]

    class_data.append({
        "Class_ID": int(class_id),
        "Image_Count": len(images)
    })

df = pd.DataFrame(class_data)

print("\nDataset Summary:")
print(df)

print("\nTotal Images:", df["Image_Count"].sum())

# -----------------------------------
# 4. Statistical analysis
# -----------------------------------

print("\nStatistical Description:")
print(df["Image_Count"].describe())

max_class = df.loc[df["Image_Count"].idxmax()]
min_class = df.loc[df["Image_Count"].idxmin()]

print("\nClass with Maximum Images:")
print(max_class)

print("\nClass with Minimum Images:")
print(min_class)

# -----------------------------------
# 5. Class distribution graph
# -----------------------------------

plt.figure(figsize=(16, 7))

sns.barplot(
    data=df,
    x="Class_ID",
    y="Image_Count"
)

plt.title("Traffic Sign Class Distribution")
plt.xlabel("Traffic Sign Class ID")
plt.ylabel("Number of Images")
plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "class_distribution.png")
)

plt.show()

# -----------------------------------
# 6. Display sample traffic signs
# -----------------------------------

fig, axes = plt.subplots(3, 4, figsize=(12, 9))

sample_classes = class_folders[:12]

for ax, class_id in zip(axes.flat, sample_classes):

    class_path = os.path.join(DATASET_PATH, class_id)

    image_files = sorted([
        f for f in os.listdir(class_path)
        if f.lower().endswith(".ppm")
    ])

    if image_files:
        image_path = os.path.join(
            class_path, image_files[0]
        )

        image = Image.open(image_path).convert("RGB")

        ax.imshow(image)
        ax.set_title(f"Class {class_id}")
        ax.axis("off")

plt.suptitle("Sample Traffic Sign Images")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "sample_traffic_signs.png")
)

plt.show()

# -----------------------------------
# 7. Analyze image dimensions
# -----------------------------------

dimensions = []

for class_id in class_folders:

    class_path = os.path.join(DATASET_PATH, class_id)

    image_files = sorted([
        f for f in os.listdir(class_path)
        if f.lower().endswith(".ppm")
    ])

    for filename in image_files[:10]:

        image_path = os.path.join(class_path, filename)

        with Image.open(image_path) as image:
            dimensions.append(image.size)

widths = [d[0] for d in dimensions]
heights = [d[1] for d in dimensions]

print("\nImage Dimension Analysis")
print("Average Width:", sum(widths) / len(widths))
print("Average Height:", sum(heights) / len(heights))
print("Minimum Width:", min(widths))
print("Maximum Width:", max(widths))

# -----------------------------------
# 8. Save analysis results
# -----------------------------------

df.to_csv(
    "outputs/class_distribution.csv",
    index=False
)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Graphs saved inside outputs/graphs/")
