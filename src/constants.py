from pathlib import Path

# paths
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data" / "train"
VAL_DIR   = BASE_DIR / "data" / "val"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "cataract_model.keras"

# data
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["Normal", "Immature", "Mature"]

# training
EPOCHS = 15
LEARNING_RATE = 1e-4   # 👈 this was missing


# Model backbone
BASE_MODEL = "MobileNetV2"
