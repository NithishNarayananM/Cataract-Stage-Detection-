import tensorflow as tf
from tensorflow.keras import layers, Model
from ..constants import IMG_SIZE, LEARNING_RATE

def _base_model(name: str):
    name = name.lower()
    if name == "efficientnetb3":
        base = tf.keras.applications.EfficientNetB3(
            include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3)
        )
    elif name == "resnet50":
        base = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3)
        )
    else:
        raise ValueError(f"Unsupported base model: {name}")
    return base

def build_classifier(n_classes: int, base_name: str = "EfficientNetB3", train_base: bool = False) -> Model:
    base = _base_model(base_name)
    base.trainable = train_base  # start frozen; fine-tune later if needed

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = inputs
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = Model(inputs, outputs, name=f"{base_name}_cataract_classifier")

    opt = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=opt,
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model
