
import zipfile
import os

zip_path = "dataset/raw/GTSRB_Final_Training_Images.zip"

print("Checking original training ZIP...")

if not os.path.exists(zip_path):
    print("ZIP file not found! Check its location.")
else:
    with zipfile.ZipFile(zip_path, "r") as archive:

        class_folders = set()

        for name in archive.namelist():
            parts = name.replace("\\", "/").split("/")

            if len(parts) >= 2 and parts[-2].isdigit():
                class_folders.add(parts[-2])

        classes = sorted(class_folders)

        print("\nTotal classes in ZIP:", len(classes))
        print("Class folders:", classes)

        print("\nZIP integrity check...")

        result = archive.testzip()

        if result is None:
            print("ZIP file is healthy!")
        else:
            print("Corrupted file:", result)
