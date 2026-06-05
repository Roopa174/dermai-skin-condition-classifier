import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
import matplotlib.pyplot as plt

print("DermAI training started...")

# =========================
# Configuration
# =========================

DATASET_PATH = "dataset"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5   # Start with 5. Later you can increase to 10 or 15.

MODEL_NAME = "derm_ai_model.keras"

# =========================
# Check Dataset
# =========================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError("Dataset folder not found. Please create a folder named 'dataset'.")

# =========================
# Load Dataset
# =========================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
num_classes = len(class_names)

print("\nDetected Classes:")
for class_name in class_names:
    print(class_name)

print(f"\nTotal Classes: {num_classes}")

# =========================
# Save Class Names
# =========================

with open("class_names.txt", "w") as file:
    for class_name in class_names:
        file.write(class_name + "\n")

print("class_names.txt saved successfully.")

# =========================
# Dataset Performance
# =========================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# =========================
# Data Augmentation
# =========================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.10)
])

# =========================
# EfficientNetB0 Transfer Learning
# =========================

base_model = EfficientNetB0(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    data_augmentation,

    # EfficientNet already has internal preprocessing, so no Rescaling needed

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(256, activation="relu"),
    layers.Dropout(0.4),

    layers.Dense(num_classes, activation="softmax")
])

# =========================
# Compile Model
# =========================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# Train Model
# =========================

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS
)

# =========================
# Save Model
# =========================

print("Saving model...")
model.save(MODEL_NAME)
print(f"Model saved successfully as {MODEL_NAME}")

# =========================
# Accuracy Chart
# =========================

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("DermAI Training vs Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("accuracy_chart.png")
plt.close()

print("Accuracy chart saved as accuracy_chart.png")

# =========================
# Loss Chart
# =========================

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("DermAI Training vs Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("loss_chart.png")
plt.close()

print("Loss chart saved as loss_chart.png")

print("DermAI training completed successfully.")