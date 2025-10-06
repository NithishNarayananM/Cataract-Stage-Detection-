import os
from pathlib import Path
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model, Model

# ----- model loading (tries common filenames) -----
BASE = Path(__file__).resolve().parents[1]
CANDIDATES = [
    BASE / "models" / "cataract_model.keras",
    BASE / "models" / "cataract_model.h5",
    BASE / "models" / "cataract_model.keras".replace(".keras", ".h5"),
]
MODEL_PATH = None
for p in CANDIDATES:
    if p.exists():
        MODEL_PATH = str(p)
        break
if MODEL_PATH is None:
    raise FileNotFoundError(f"No model file found. Checked: {CANDIDATES}")

print(f"[predict.py] Loading model from: {MODEL_PATH}")
model = load_model(MODEL_PATH)
print("[predict.py] Model loaded.")

# Class names (must match training order)
CLASS_NAMES = ["Immature", "Mature", "Normal"]

# Useful layer types for detection
CONV_LAYER_TYPES = (tf.keras.layers.Conv2D,
                    tf.keras.layers.SeparableConv2D,
                    tf.keras.layers.DepthwiseConv2D)


# ---------------- utilities ----------------
def _preprocess(img_path, target_size=(224, 224)):
    """Load image and apply mobilenet_v2 preprocess_input (float32)."""
    img = tf.keras.utils.load_img(img_path, target_size=target_size)
    arr = tf.keras.utils.img_to_array(img)  # float32 0..255
    arr = np.expand_dims(arr, axis=0)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)  # correct preprocessing
    return arr


def _find_backbone_with_conv(model):
    """
    Find a sub-model (or model itself) that contains Conv layers.
    Prefer the deepest nested model that contains convs.
    Returns a layer-like object (could be the model) or None.
    """
    # If the model itself contains conv layers, use it
    if any(isinstance(l, CONV_LAYER_TYPES) for l in model.layers):
        return model

    # Search nested layers in reverse (prefer deeper ones)
    for layer in reversed(model.layers):
        # many nested models are Model/Sequential and have .layers
        if hasattr(layer, "layers"):
            # check inner layers for conv
            inner = layer
            if any(isinstance(l, CONV_LAYER_TYPES) for l in inner.layers):
                return inner

    # no conv-containing submodel found
    return None


def _get_last_conv(layer_like):
    """Return the last convolutional layer object inside a model/layer that has .layers"""
    # If layer_like itself is a conv layer
    if isinstance(layer_like, CONV_LAYER_TYPES):
        return layer_like

    if hasattr(layer_like, "layers"):
        for l in reversed(layer_like.layers):
            if isinstance(l, CONV_LAYER_TYPES):
                return l
    return None


# ---------------- prediction ----------------
def predict_image(img_path):
    """
    Returns: (prediction_label, confidence_float, probs_dict)
    """
    x = _preprocess(img_path)
    preds = model.predict(x, verbose=0)
    probs = preds[0]
    idx = int(np.argmax(probs))
    label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else str(idx)
    probs_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(min(len(CLASS_NAMES), len(probs)))}
    return label, float(probs[idx]), probs_dict


# ---------------- heatmap (Grad-CAM with robust fallback) ----------------
def generate_heatmap(img_path, output_path, alpha=0.4):
    """
    Generate Grad-CAM if possible; otherwise produce a saliency map.
    Saves the overlay image to output_path and returns output_path.
    """
    x = _preprocess(img_path)  # preprocessed input (1, H, W, 3)

    # Try to locate a conv-containing backbone (e.g., MobileNetV2 block)
    backbone = _find_backbone_with_conv(model)
    if backbone is None:
        print("[predict.py] No conv backbone found in model - falling back to saliency.")
        return _generate_saliency(x, img_path, output_path, alpha)

    last_conv = _get_last_conv(backbone)
    if last_conv is None:
        print("[predict.py] Backbone found but no Conv2D inside - falling back to saliency.")
        return _generate_saliency(x, img_path, output_path, alpha)

    print(f"[predict.py] Using backbone: {backbone.name} ; last conv: {last_conv.name}")

    # Build grad model: model.input -> (last_conv.output, model.output)
    try:
        grad_model = Model(inputs=model.input, outputs=[last_conv.output, model.output])
    except Exception as e:
        print("[predict.py] Failed to build grad_model for Grad-CAM:", e)
        print("[predict.py] Falling back to saliency map.")
        return _generate_saliency(x, img_path, output_path, alpha)

    # Compute gradients
    try:
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(x)
            pred_index = tf.argmax(predictions[0])
            loss = predictions[:, pred_index]

        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            raise RuntimeError("Gradients are None (cannot compute Grad-CAM).")
    except Exception as e:
        print("[predict.py] Error computing gradients for Grad-CAM:", e)
        print("[predict.py] Falling back to saliency map.")
        return _generate_saliency(x, img_path, output_path, alpha)

    # channel-wise pooled grads
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (C,)
    conv_outputs_arr = conv_outputs[0].numpy()            # (H, W, C)
    pooled_grads_arr = pooled_grads.numpy()

    # weight feature maps
    for i in range(conv_outputs_arr.shape[-1]):
        conv_outputs_arr[:, :, i] *= pooled_grads_arr[i]

    heatmap = np.mean(conv_outputs_arr, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() == 0:
        heatmap = np.zeros_like(heatmap)
    else:
        heatmap = heatmap / (heatmap.max() + 1e-8)

    # Convert to 0..255 uint8
    heatmap = np.uint8(255 * heatmap)
    # Resize to original (we will read original and resize)
    orig = cv2.imread(img_path)
    if orig is None:
        raise FileNotFoundError(f"Could not read image for overlay: {img_path}")
    orig_h, orig_w = orig.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (orig_w, orig_h))
    heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(orig, 1 - alpha, heatmap_color, alpha, 0)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, overlay)
    print("[predict.py] Grad-CAM saved to:", output_path)
    return output_path


def _generate_saliency(x_preprocessed, img_path, output_path, alpha=0.4):
    """
    Fallback saliency (gradient wrt input) when Grad-CAM cannot be used.
    x_preprocessed: preprocessed input (1,H,W,3)
    """
    print("[predict.py] Generating saliency map (fallback).")
    x_tensor = tf.convert_to_tensor(x_preprocessed)
    x_tensor = tf.cast(x_tensor, tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x_tensor)
        preds = model(x_tensor)
        pred_index = tf.argmax(preds[0])
        loss = preds[:, pred_index]

    grads = tape.gradient(loss, x_tensor)[0].numpy()  # (H,W,3)
    # simple saliency: mean absolute gradient across channels
    saliency = np.mean(np.abs(grads), axis=-1)
    if saliency.max() == 0:
        saliency = np.zeros_like(saliency)
    else:
        saliency = saliency / (saliency.max() + 1e-8)

    saliency = np.uint8(255 * saliency)
    orig = cv2.imread(img_path)
    if orig is None:
        raise FileNotFoundError(f"Could not read image for saliency overlay: {img_path}")
    orig_h, orig_w = orig.shape[:2]
    saliency = cv2.resize(saliency, (orig_w, orig_h))
    saliency_color = cv2.applyColorMap(saliency, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig, 1 - alpha, saliency_color, alpha, 0)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, overlay)
    print("[predict.py] Saliency saved to:", output_path)
    return output_path
