import os
import pandas as pd

# ==========================================================
# DermAI - HAM10000 Dataset Verification
# ==========================================================
# This script verifies that every image mentioned in
# HAM10000_metadata.csv is placed in the correct class folder.
# ==========================================================

SOURCE_PATH = SOURCE_PATH = r"C:\Users\reply\Downloads\archive" 
METADATA_FILE = os.path.join(SOURCE_PATH, "HAM10000_metadata.csv")
DATASET_PATH = "dataset"

print("Starting dataset verification...")

if not os.path.exists(METADATA_FILE):
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_FILE}\n"
        "Please check SOURCE_PATH in verify_ham10000.py"
    )

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError("dataset folder not found. Run organize_ham10000.py first.")

metadata = pd.read_csv(METADATA_FILE)

wrong_or_missing = 0
checked = 0

for _, row in metadata.iterrows():
    image_id = str(row["image_id"])
    correct_class = str(row["dx"])
    image_file = image_id + ".jpg"

    expected_path = os.path.join(DATASET_PATH, correct_class, image_file)
    checked += 1

    if not os.path.exists(expected_path):
        wrong_or_missing += 1
        print("Not found in correct folder:", image_file, "Expected class:", correct_class)

print("\nVerification completed.")
print("Checked images:", checked)
print("Wrong or missing images:", wrong_or_missing)

if wrong_or_missing == 0:
    print("Dataset is arranged correctly.")
else:
    print("Some images are missing or not arranged correctly.")
