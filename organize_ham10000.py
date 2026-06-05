import os
import shutil
import pandas as pd

# Change this path to your extracted HAM10000 folder
SOURCE_PATH = r"C:\Users\reply\Downloads\archive"

METADATA_FILE = os.path.join(SOURCE_PATH, "HAM10000_metadata.csv")
IMAGE_FOLDER_1 = os.path.join(SOURCE_PATH, "HAM10000_images_part_1")
IMAGE_FOLDER_2 = os.path.join(SOURCE_PATH, "HAM10000_images_part_2")

OUTPUT_DATASET = "dataset"

CLASS_NAMES = {
    "akiec": "Actinic keratoses",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}

print("Starting HAM10000 organization using metadata...")

if not os.path.exists(METADATA_FILE):
    raise FileNotFoundError(f"Metadata file not found: {METADATA_FILE}")

metadata = pd.read_csv(METADATA_FILE)

print("Metadata loaded.")
print("Total metadata records:", len(metadata))

os.makedirs(OUTPUT_DATASET, exist_ok=True)

for class_code in CLASS_NAMES:
    os.makedirs(os.path.join(OUTPUT_DATASET, class_code), exist_ok=True)

copied = 0
missing = 0

for _, row in metadata.iterrows():
    image_id = str(row["image_id"])
    class_code = str(row["dx"])

    image_file = image_id + ".jpg"

    source_1 = os.path.join(IMAGE_FOLDER_1, image_file)
    source_2 = os.path.join(IMAGE_FOLDER_2, image_file)

    destination = os.path.join(OUTPUT_DATASET, class_code, image_file)

    if os.path.exists(source_1):
        shutil.copy2(source_1, destination)
        copied += 1
    elif os.path.exists(source_2):
        shutil.copy2(source_2, destination)
        copied += 1
    else:
        print("Missing:", image_file)
        missing += 1

print("\nCompleted.")
print("Copied images:", copied)
print("Missing images:", missing)

print("\nClass-wise count:")
for class_code, full_name in CLASS_NAMES.items():
    folder = os.path.join(OUTPUT_DATASET, class_code)
    count = len([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    print(f"{class_code} - {full_name}: {count}")