import os
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
import keras
import mediapipe as mp

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "final_bi_gru.keras"
CLASSES_PATH = APP_DIR / "classes.json"
SEQ_LEN = 64
N_FEATURES = 195

st.set_page_config(page_title="Sign Language Recognition", page_icon="🤟", layout="centered")

# ---------- Model loading ----------
def get_secret(name, default=""):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)

@st.cache_resource(show_spinner="Loading the trained Bi-GRU model...")
def load_model():
    """Load a local model first, otherwise download the pinned Kaggle Model artifact."""
    model_path = MODEL_PATH
    if not model_path.exists():
        handle = get_secret(
            "KAGGLE_MODEL_HANDLE",
            "mkhaleddeaf/sign-language-bigru/Keras/default/1",
        )
        try:
            for key_name in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
                secret_value = get_secret(key_name)
                if secret_value:
                    os.environ[key_name] = str(secret_value)
            import kagglehub
            downloaded = Path(kagglehub.model_download(handle))
            candidates = []
            if downloaded.is_file() and downloaded.suffix.lower() in {".keras", ".h5", ".hdf5"}:
                candidates.append(downloaded)
            if downloaded.is_dir():
                candidates.extend(sorted(downloaded.rglob("*.keras")))
                candidates.extend(sorted(downloaded.rglob("*.h5")))
                candidates.extend(sorted(downloaded.rglob("*.hdf5")))
                # TensorFlow SavedModel directories are supported by this project's
                # pinned TensorFlow/Keras 2.15 runtime.
                candidates.extend(
                    p for p in downloaded.rglob("saved_model.pb")
                    if p.is_file()
                )
                candidates = [
                    p.parent if p.name == "saved_model.pb" else p
                    for p in candidates
                ]
            # Preserve order and remove duplicate paths.
            candidates = list(dict.fromkeys(candidates))
            if not candidates:
                raise FileNotFoundError(
                    f"No supported Keras (.keras/.h5) or TensorFlow SavedModel artifact found under {downloaded}"
                )
            model_path = candidates[0]
        except Exception as e:
            raise RuntimeError(
                f"Could not download/load an artifact from Kaggle model '{handle}'. "
                "Check that the model is accessible and configure KAGGLE_USERNAME and "
                "KAGGLE_KEY in Streamlit Secrets if authentication is required. "
                f"Details: {e}"
            ) from e

    # Use standalone Keras 3 consistently with the pinned TensorFlow 2.16 runtime.
    # Explicitly register the built-in initializer to handle artifacts whose
    # serialized config stores the fully-qualified Keras identifier.
    model = keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={
            "Orthogonal": keras.initializers.Orthogonal,
            "keras.initializers.Orthogonal": keras.initializers.Orthogonal,
        },
    )
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError(f"Expected a single model input, got {input_shape}.")
        input_shape = input_shape[0]
    if len(input_shape) != 3 or input_shape[-2:] != (SEQ_LEN, N_FEATURES):
        raise ValueError(
            f"Expected model input shape (None, {SEQ_LEN}, {N_FEATURES}), got {input_shape}."
        )

    output_shape = model.output_shape
    if isinstance(output_shape, list):
        if len(output_shape) != 1:
            raise ValueError(f"Expected a single model output, got {output_shape}.")
        output_shape = output_shape[0]
    if output_shape[-1] != len(classes):
        raise ValueError(
            f"Model outputs {output_shape[-1]} classes, but classes.json contains {len(classes)}."
        )
    return model, classes

# ---------- Video -> MediaPipe landmarks ----------
POSE_KEEP = [11, 12, 13, 14, 15, 16]
LEFT_HAND = slice(0, 21)
RIGHT_HAND = slice(21, 42)
L_SHOULDER, R_SHOULDER = 42, 43

def extract_raw_sequence(video_path):
    """Extract (T, 48, 3) in the same point order used by the notebook."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open this video file.")
    rows = []
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = holistic.process(rgb)
            lh = np.full((21, 3), np.nan, dtype=np.float32)
            rh = np.full((21, 3), np.nan, dtype=np.float32)
            pose = np.full((6, 3), np.nan, dtype=np.float32)

            if result.left_hand_landmarks:
                lh = np.array([[p.x, p.y, p.z] for p in result.left_hand_landmarks.landmark], dtype=np.float32)
            if result.right_hand_landmarks:
                rh = np.array([[p.x, p.y, p.z] for p in result.right_hand_landmarks.landmark], dtype=np.float32)
            if result.pose_landmarks:
                pose = np.array([
                    [result.pose_landmarks.landmark[i].x,
                     result.pose_landmarks.landmark[i].y,
                     result.pose_landmarks.landmark[i].z]
                    for i in POSE_KEEP
                ], dtype=np.float32)
            rows.append(np.concatenate([lh, rh, pose], axis=0))
    cap.release()
    if not rows:
        raise ValueError("No frames were found in the uploaded video.")
    return np.stack(rows, axis=0)

def hand_masks(x):
    left = ~np.isnan(x[:, 0, 0])
    right = ~np.isnan(x[:, 21, 0])
    return np.stack([left, right], axis=1).astype(np.float32)

def fill_short_gaps(x, masks, max_gap=3):
    x, masks = x.copy(), masks.copy()
    for h, hand in enumerate([LEFT_HAND, RIGHT_HAND]):
        seen = np.flatnonzero(masks[:, h] > 0)
        for a, b in zip(seen[:-1], seen[1:]):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                w = (np.arange(a + 1, b) - a) / (b - a)
                x[a + 1:b, hand] = (1 - w)[:, None, None] * x[a, hand] + w[:, None, None] * x[b, hand]
                masks[a + 1:b, h] = 1.0
    return x, masks

def normalize_body(x):
    ls, rs = x[:, L_SHOULDER], x[:, R_SHOULDER]
    center = (ls + rs) / 2
    width = np.linalg.norm(ls[:, :2] - rs[:, :2], axis=1)
    scale = np.nanmedian(width)
    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1.0
    return (x - center[:, None, :]) / scale

def preprocess_sequence(raw):
    masks = hand_masks(raw)
    x, masks = fill_short_gaps(raw, masks)
    x = normalize_body(x)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x.astype(np.float32), masks

def build_features(feats, masks, length=64):
    # Dataset A: no motion-based frame removal, 64 frames.
    keep = np.arange(len(feats))
    if len(keep) > length:
        keep = keep[np.linspace(0, len(keep)-1, length).round().astype(int)]
    f = feats[keep][:, :, :2]
    m = masks[keep]
    t = len(keep)
    vel = np.zeros_like(f)
    vel[1:] = f[1:] - f[:-1]
    for h, hand in enumerate([LEFT_HAND, RIGHT_HAND]):
        both_seen = np.zeros(t, dtype=bool)
        both_seen[1:] = (m[1:, h] > 0) & (m[:-1, h] > 0)
        vel[~both_seen, hand] = 0
    dt = np.zeros(t, dtype=np.float32)
    dt[1:] = np.minimum(np.diff(keep), 10) / 10.0
    sequence = np.concatenate([f.reshape(t, -1), vel.reshape(t, -1), m, dt[:, None]], axis=1)
    out = np.zeros((length, N_FEATURES), dtype=np.float32)
    out[:t] = sequence
    return out

# ---------- User interface ----------
st.title("🤟 Sign Language Recognition")
st.caption("An isolated-sign classifier built with a Bidirectional GRU")
st.markdown(
    "Upload a short video showing **one sign**. The model predicts one of the 30 signs "
    "included in the project. It does not translate continuous signing or full sentences."
)

with st.expander("Recording tips"):
    st.markdown(
        "- Keep your upper body and both hands inside the frame.\n"
        "- Use good lighting and a plain background.\n"
        "- Record one sign at a time, with a little space before and after the movement.\n"
        "- Use a front-facing camera and avoid very fast camera movement."
    )

uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv", "webm"])
if uploaded is not None:
    st.video(uploaded)
    if st.button("Recognize sign", type="primary", use_container_width=True):
        tmp_path = None
        try:
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name
            with st.spinner("Extracting landmarks and running the model..."):
                raw = extract_raw_sequence(tmp_path)
                processed, masks = preprocess_sequence(raw)
                model_input = build_features(processed, masks)[None, ...]
                model, classes = load_model()
                probs = model.predict(model_input, verbose=0)[0]
                order = np.argsort(probs)[::-1][:5]
            best = int(order[0])
            st.success(f"Predicted sign: **{classes[best]}**")
            st.metric("Model confidence", f"{probs[best] * 100:.1f}%")
            st.subheader("Top 5 predictions")
            for idx in order:
                st.write(f"**{classes[int(idx)]}** — {probs[int(idx)] * 100:.1f}%")
                st.progress(float(probs[int(idx)]))
            st.caption(
                "Confidence is the model's softmax score, not a guarantee of correctness. "
                "Video-derived MediaPipe landmarks may differ from the dataset's original extraction pipeline."
            )
        except Exception as e:
            st.error(f"Could not run recognition: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

st.divider()
st.caption("Project by Mohamed Khaled Khamis · Student ID: 2204195")
