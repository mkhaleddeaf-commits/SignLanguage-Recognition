"""
model_loader.py
Gets the trained model from Kaggle Models (or a local file) and loads it.

WHY WEIGHTS ONLY: a .keras file also stores the layer *configuration*, and that configuration changes
between Keras versions (e.g. `quantization_config`, `input_axes`), which makes load_model() fail
whenever the app and the Kaggle notebook use different versions. The architecture is fixed and known
(Input -> Masking -> Bi-GRU(128) -> Dropout(0.3) -> Dense(30)), so we rebuild it here and load only
the weights, which do not depend on the Keras version.
"""
import os
from pathlib import Path

import keras

from pipeline import N_FEATURES, SEQ_LEN

# Kaggle Models handle: owner/model/framework/variation/version
DEFAULT_HANDLE = "mkhaleddeaf/sign-language-bigru/Keras/default/1"
WEIGHT_SUFFIXES = (".keras", ".h5", ".hdf5")


def build_model(n_classes=30, units=128, dropout=0.3):
    """Same architecture as `build_model('bi_gru', ...)` in the training notebook (Cell 26)."""
    return keras.Sequential([
        keras.layers.Input(shape=(SEQ_LEN, N_FEATURES)),
        keras.layers.Masking(mask_value=0.0),                 # padded frames are all zeros
        keras.layers.Bidirectional(keras.layers.GRU(units)),  # forward + backward, outputs concatenated
        keras.layers.Dropout(dropout),
        keras.layers.Dense(n_classes, activation="softmax"),
    ])


def find_artifact(root):
    """Return the model file inside a downloaded Kaggle folder (or the file itself)."""
    root = Path(root)
    if root.is_file():
        return root
    for suffix in WEIGHT_SUFFIXES:
        found = sorted(root.rglob(f"*{suffix}"))
        if found:
            return found[0]
    raise FileNotFoundError(f"No .keras / .h5 model file found under {root}")


def download_from_kaggle(handle, username="", key=""):
    """Download the model from Kaggle Models with kagglehub and return the model file path."""
    if username and key:                       # only needed for private models
        os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = str(username), str(key)
    import kagglehub
    try:
        folder = kagglehub.model_download(handle)
    except Exception:
        parts = handle.strip("/").split("/")
        if len(parts) == 5:                    # retry without the version number = latest version
            folder = kagglehub.model_download("/".join(parts[:4]))
        else:
            raise
    return find_artifact(folder)


def load_trained_model(model_file, n_classes):
    """Rebuild the architecture and load only the trained weights from the saved file."""
    model = build_model(n_classes=n_classes)
    model.load_weights(str(model_file))        # reads the weights stored inside the .keras archive
    return model
