"""
Sign Language Recognition - Streamlit app
Tab 1: upload a video  -> landmarks are drawn frame by frame while it is processed, then the prediction is shown.
Tab 2: live webcam     -> landmarks are drawn on the live stream and the prediction updates continuously.
"""
# IMPORTANT: keep this import FIRST. If TensorFlow is imported before streamlit_webrtc (pylibsrtp),
# the process crashes with a segmentation fault (native library conflict).
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import collections
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import av
import cv2
import imageio.v2 as imageio
import keras
import tensorflow as tf  # noqa: F401  (Keras 3 uses the TensorFlow backend)
import numpy as np
import pandas as pd
import streamlit as st

from landmarks import draw_landmarks, draw_text, extract_landmarks, make_holistic
from pipeline import N_FEATURES, SEQ_LEN, predict_probs, trim_to_hand_span

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "final_bi_gru.keras"
CLASSES_PATH = APP_DIR / "classes.json"
MAX_UPLOAD_FRAMES = 300          # safety cap for uploaded videos (after fps resampling)
RTC_CONFIG = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}

st.set_page_config(page_title="Sign Language Recognition", page_icon="\U0001F91F", layout="wide")


# ----------------------------------------------------------------------------
# Model loading (cached): local file first, otherwise download from Kaggle Models
# ----------------------------------------------------------------------------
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
        handle = get_secret("KAGGLE_MODEL_HANDLE", "mkhaleddeaf/sign-language-bigru/Keras/default/1")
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
            candidates = list(dict.fromkeys(candidates))   # keep order, drop duplicates
            if not candidates:
                raise FileNotFoundError(f"No supported Keras (.keras/.h5) artifact found under {downloaded}")
            model_path = candidates[0]
        except Exception as e:
            raise RuntimeError(
                f"Could not download/load an artifact from Kaggle model '{handle}'. "
                "Check that the model is accessible and configure KAGGLE_USERNAME and "
                f"KAGGLE_KEY in Streamlit Secrets if authentication is required. Details: {e}"
            ) from e

    # Keras 3 loader; the Orthogonal initializer is registered explicitly because the
    # serialized config can store its fully-qualified identifier.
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

    # Validate that the artifact matches this app (input (64, 195), one output per class)
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if len(input_shape) != 3 or tuple(input_shape[-2:]) != (SEQ_LEN, N_FEATURES):
        raise ValueError(f"Expected model input shape (None, {SEQ_LEN}, {N_FEATURES}), got {input_shape}.")
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]
    if output_shape[-1] != len(classes):
        raise ValueError(f"Model outputs {output_shape[-1]} classes, but classes.json has {len(classes)}.")
    return model, classes


try:
    model, classes = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

# ----------------------------------------------------------------------------
# Sidebar settings
# ----------------------------------------------------------------------------
st.sidebar.header("Settings")
mirror = st.sidebar.checkbox(
    "Mirror input (flip horizontally)", value=False,
    help="If a one-handed sign lights up the wrong hand (L/R) in the HUD, toggle this.")
resample = st.sidebar.checkbox(
    "Resample uploaded video to the FPS below", value=True,
    help="Untick to use every frame of the uploaded video (native FPS). "
         "Compare both on a test clip and keep whichever matches the dataset better.")
target_fps = st.sidebar.slider(
    "Processing FPS", 8, 30, 15,
    help="ISLR sequences are short (median ~22 frames), so the model expects ~15 fps motion. "
         "Videos are resampled to this rate.")
trim_span = st.sidebar.checkbox(
    "Trim to hand-active span", value=True,
    help="Crop idle frames before/after the sign (recommended for live / free-form video).")
min_conf = st.sidebar.slider("Minimum confidence to show a sign", 0.0, 1.0, 0.40, 0.05)
st.sidebar.caption("Model: Bi-GRU + augmentation | 30 signs | test accuracy 72.4% (unseen signers)")

st.title("🤟 Sign Language Recognition")
st.caption("Isolated sign classification from MediaPipe landmarks (30 ISLR signs). "
           "Colored skeleton = exactly the 48 landmarks the model sees: "
           "green = left hand, red = right hand, orange = shoulders/elbows/wrists.")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def resize_even(frame, max_w=640):
    """Downscale (keeping aspect ratio) and force even width/height (needed by H.264)."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_w / w)
    nw, nh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    return cv2.resize(frame, (nw, nh)) if (nw, nh) != (w, h) else frame


def top_k_frame(probs, k=5):
    idx = np.argsort(probs)[::-1][:k]
    return pd.DataFrame({"sign": [classes[i] for i in idx], "probability": [float(probs[i]) for i in idx]}).set_index("sign")


# ----------------------------------------------------------------------------
# Tab 1: uploaded video
# ----------------------------------------------------------------------------
def process_uploaded_video(file_bytes, suffix):
    """Run Holistic on every sampled frame, show the landmarks live, build the annotated mp4 and predict."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_bytes)
    tmp.close()

    cap = cv2.VideoCapture(tmp.name)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or src_fps > 240:
        src_fps = 30.0
    step = max(1, int(round(src_fps / target_fps))) if resample else 1   # keep every `step`-th frame
    out_fps = src_fps / step
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    live_frame = st.empty()      # shows each frame WITH landmarks while processing
    live_status = st.empty()
    progress = st.progress(0.0, text="Extracting landmarks...")

    frames_rgb, raw_seq = [], []
    idx = 0
    with make_holistic() as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                frame = resize_even(frame)
                if mirror:
                    frame = cv2.flip(frame, 1)
                results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pts = extract_landmarks(results)
                draw_landmarks(frame, pts)
                left_on, right_on = not np.isnan(pts[0, 0]), not np.isnan(pts[21, 0])
                draw_text(frame, [f"frame {len(raw_seq) + 1}", f"L hand: {'on' if left_on else 'off'}   R hand: {'on' if right_on else 'off'}"])
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames_rgb.append(rgb)
                raw_seq.append(pts)
                live_frame.image(rgb, channels="RGB", use_column_width=True)
                live_status.caption(f"Left hand: {'detected' if left_on else 'missing'} | Right hand: {'detected' if right_on else 'missing'}")
                if len(raw_seq) >= MAX_UPLOAD_FRAMES:
                    break
            idx += 1
            progress.progress(min(idx / total, 1.0), text="Extracting landmarks...")
    cap.release()
    os.unlink(tmp.name)
    progress.empty()
    live_frame.empty()
    live_status.empty()

    if len(raw_seq) < 5:
        return {"error": "The video has fewer than 5 usable frames."}

    # Encode the annotated video as H.264 so every browser can play it
    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    with imageio.get_writer(out_path, fps=out_fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1) as writer:
        for f in frames_rgb:
            writer.append_data(f)
    video_bytes = open(out_path, "rb").read()
    os.unlink(out_path)

    raw = np.stack(raw_seq)                              # (T, 48, 3) with NaN for missing points
    used = trim_to_hand_span(raw) if trim_span else raw
    if used is None or len(used) < 5:
        return {"error": "No hands were detected in this video. Make sure your hands are visible.", "video": video_bytes}

    probs, X, T, masks = predict_probs(model, used)
    return {"video": video_bytes, "probs": probs, "T": T, "n_frames": len(raw), "n_used": len(used),
            "masks": masks, "hand_frames": float((~np.isnan(raw[:, 0, 0]) | ~np.isnan(raw[:, 21, 0])).mean())}


tab_upload, tab_live = st.tabs(["📁 Upload a video", "🎥 Live webcam"])

with tab_upload:
    up = st.file_uploader("Upload a short video of ONE sign (a few seconds, upper body visible)",
                          type=["mp4", "mov", "avi", "mkv", "webm"])
    if up is not None and st.button("Run recognition", type="primary"):
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        st.session_state["upload_result"] = process_uploaded_video(up.getvalue(), suffix)

    res = st.session_state.get("upload_result")
    if res:
        if "error" in res:
            st.warning(res["error"])
        if "video" in res:
            col_video, col_pred = st.columns([3, 2])
            with col_video:
                st.subheader("Video with the extracted landmarks")
                st.video(res["video"])
            if "probs" in res:
                probs = res["probs"]
                best = int(np.argmax(probs))
                with col_pred:
                    st.subheader("Prediction")
                    if probs[best] >= min_conf:
                        st.metric("Predicted sign", classes[best], f"{probs[best] * 100:.1f}% confidence")
                    else:
                        st.metric("Predicted sign", "Not sure", f"best guess: {classes[best]} ({probs[best] * 100:.1f}%)")
                    st.bar_chart(top_k_frame(probs), horizontal=True)
                st.subheader("What the pipeline did")
                c1, c2, c3 = st.columns(3)
                c1.metric("Frames sampled", res["n_frames"])
                c2.metric("Frames fed to model", f"{res['T']} / {SEQ_LEN}")
                c3.metric("Frames with a hand", f"{res['hand_frames'] * 100:.0f}%")
                st.caption(f"Model input shape: ({SEQ_LEN}, {N_FEATURES}) = x/y positions, velocities, 2 hand masks, time gap.")
                st.line_chart(pd.DataFrame({"left hand detected": res["masks"][:res["T"], 0],
                                            "right hand detected": res["masks"][:res["T"], 1]}))


# ----------------------------------------------------------------------------
# Tab 2: live webcam (streamlit-webrtc)
# ----------------------------------------------------------------------------
class SignProcessor(VideoProcessorBase):
    """Runs on the video thread: Holistic -> draw landmarks -> keep a rolling buffer.
    A second background thread predicts from the buffer every 0.5 s."""

    def __init__(self, model, classes):
        self.model, self.classes = model, classes
        self.holistic = make_holistic()
        self.lock = threading.Lock()
        self.buffer = collections.deque(maxlen=200)      # newest (48, 3) landmark frames
        self.last_buffered = 0.0
        self.result = {"label": None, "conf": 0.0, "probs": None, "note": "Show your hands to start"}
        # Settings updated from the Streamlit script
        self.mirror, self.fps, self.window_s, self.trim, self.min_conf = True, 15, 3.0, True, 0.4
        self._stop = threading.Event()
        threading.Thread(target=self._predict_loop, daemon=True).start()

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        if self.mirror:
            img = cv2.flip(img, 1)
        results = self.holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pts = extract_landmarks(results)
        draw_landmarks(img, pts)

        now = time.time()
        if now - self.last_buffered >= 1.0 / self.fps:   # subsample the webcam to the training frame rate
            self.last_buffered = now
            with self.lock:
                self.buffer.append(pts)

        with self.lock:
            r = dict(self.result)
        left_on, right_on = not np.isnan(pts[0, 0]), not np.isnan(pts[21, 0])
        if r["label"] and r["conf"] >= self.min_conf:
            lines = [f"{r['label']}  {r['conf'] * 100:.0f}%"]
        else:
            lines = [r["note"]]
        lines.append(f"L hand: {'on' if left_on else 'off'}   R hand: {'on' if right_on else 'off'}")
        draw_text(img, lines)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _predict_loop(self):
        while not self._stop.is_set():
            time.sleep(0.5)
            try:
                with self.lock:
                    seq = list(self.buffer)[-int(self.window_s * self.fps):]
                if len(seq) < 8:
                    continue
                raw = np.stack(seq)
                recent_hand = (~np.isnan(raw[-5:, 0, 0]) | ~np.isnan(raw[-5:, 21, 0])).any()
                if not recent_hand:                      # hands lowered -> clear the prediction
                    with self.lock:
                        self.result = {"label": None, "conf": 0.0, "probs": None, "note": "Waiting for a sign..."}
                    continue
                used = trim_to_hand_span(raw) if self.trim else raw
                if used is None or len(used) < 5:
                    continue
                probs, _, _, _ = predict_probs(self.model, used)
                best = int(np.argmax(probs))
                with self.lock:
                    self.result = {"label": self.classes[best], "conf": float(probs[best]),
                                   "probs": probs, "note": "Not sure yet..."}
            except Exception as e:                       # never kill the prediction thread
                with self.lock:
                    self.result["note"] = f"error: {e}"

    def __del__(self):
        self._stop.set()


with tab_live:
    st.write("Click **START**, allow camera access, and perform a sign with your upper body visible. "
             "The prediction is computed on a sliding window of the last few seconds.")
    window_s = st.slider("Sliding window (seconds)", 1.5, 6.0, 3.0, 0.5,
                         help="How much recent video is given to the model for each prediction.")
    ctx = webrtc_streamer(
        key="live-sign",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
        video_processor_factory=lambda: SignProcessor(model, classes),
        async_processing=True,
    )
    live_chart = st.empty()
    # NOTE: this loop blocks the script on purpose, so this tab must stay the LAST block of the file.
    while ctx.state.playing:
        vp = ctx.video_processor
        if vp is not None:
            # Push the current sidebar settings to the processor
            vp.mirror, vp.fps, vp.window_s, vp.trim, vp.min_conf = (not mirror), target_fps, window_s, trim_span, min_conf
            with vp.lock:
                probs = None if vp.result["probs"] is None else vp.result["probs"].copy()
            if probs is not None:
                live_chart.bar_chart(top_k_frame(probs), horizontal=True)
            else:
                live_chart.caption("No prediction yet - show your hands.")
        time.sleep(0.4)
