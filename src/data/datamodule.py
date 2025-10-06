import tensorflow as tf
from pathlib import Path
from ..constants import TRAIN_DIR, VAL_DIR, IMG_SIZE, BATCH_SIZE

AUTOTUNE = tf.data.AUTOTUNE

def _augment():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1)
    ], name="augmenter")

def get_datasets():
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        Path(TRAIN_DIR),
        labels="inferred",
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        Path(VAL_DIR),
        labels="inferred",
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # cache & prefetch
    aug = _augment()
    def _prep(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        return aug(x), y

    def _prep_val(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        return x, y

    train_ds = train_ds.map(_prep, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
    val_ds   = val_ds.map(_prep_val, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
    return train_ds, val_ds
