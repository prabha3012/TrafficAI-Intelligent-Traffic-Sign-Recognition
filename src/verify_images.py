
import os
import zipfile

zip_path = "dataset/raw/GTSRB_Final_Training_Images.zip"
root = "dataset/raw"

with zipfile.ZipFile(zip_path, "r") as archive:

    zip_images = [
        name for name in archive.namelist()
        if name.lower().endswith(".ppm")
    ]

    missing = [
        name for name in zip_images
        if not os.path.isfile(os.path.join(root, name))
    ]

print("Images in original ZIP:", len(zip_images))
print("Missing extracted images:", len(missing))

if missing:
    print("\nFirst 20 missing files:")
    for name in missing[:20]:
        print(name)
else:
    print("\nAll images extracted successfully!")
