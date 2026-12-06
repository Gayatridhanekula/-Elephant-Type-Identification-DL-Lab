import os
import tensorflow as tf

DATASET_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

for label in ["african", "asian"]:
    folder = os.path.join(DATASET_DIR, label)
    count = len(os.listdir(folder)) if os.path.exists(folder) else 0
    print(f"Found {count} images in {folder}")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

print("Class names:", train_ds.class_names)
