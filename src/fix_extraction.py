
import os
import zipfile

zip_path = "dataset/raw/GTSRB_Final_Training_Images.zip"
output_path = "dataset/raw"

print("Checking missing images...")

with zipfile.ZipFile(zip_path, "r") as archive:

    image_files = [
        name for name in archive.namelist()
        if name.lower().endswith(".ppm")
    ]

    missing_files = []

    for name in image_files:
        destination = os.path.join(output_path, name)

        if not os.path.isfile(destination):
            missing_files.append(name)

    print("Missing images:", len(missing_files))

    # Extract only missing images
    for i, name in enumerate(missing_files, 1):
        archive.extract(name, output_path)

        if i % 100 == 0:
            print(f"Recovered {i}/{len(missing_files)} images")

print("\nRecovery completed!")
print("Images recovered:", len(missing_files))
