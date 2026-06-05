import os

DATASET_PATH = "dataset"

print("Checking dataset folder...")

if not os.path.exists(DATASET_PATH):
    print("Dataset folder not found.")
else:
    print("Dataset folder found.")

    for item in sorted(os.listdir(DATASET_PATH)):
        item_path = os.path.join(DATASET_PATH, item)

        if os.path.isdir(item_path):
            image_count = len([
                file for file in os.listdir(item_path)
                if file.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            print(f"Folder: {item} | Images: {image_count}")
        else:
            print(f"Not a folder: {item}")
