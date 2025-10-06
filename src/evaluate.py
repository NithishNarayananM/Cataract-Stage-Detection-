import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from constants import VAL_DIR, IMG_SIZE, BATCH_SIZE, MODEL_PATH, CLASS_NAMES

# Dataset
val_ds = image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate
loss, acc = model.evaluate(val_ds)
print(f"Validation Accuracy: {acc:.4f}")
print(f"Validation Loss: {loss:.4f}")
