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
import numpy as np
import pandas as pd
import streamlit as st

from landmarks import draw_landmarks, draw_text, extract_landmarks, make_holistic
from model_loader import DEFAULT_HANDLE, download_from_kaggle, load_trained_model
from pipeline import N_FEATURES, SEQ_LEN, predict_probs, trim_to_hand_span
from video_utils import encode_mp4, process_video

APP_DIR = Path(__file__).resolve().parent
LOCAL_MODEL = APP_DIR / "models" / "final_bi_gru.keras"    # optional: used instead of Kaggle if present
CLASSES_PATH = APP_DIR / "classes.json"
MAX_UPLOAD_FRAMES = 300
RTC_CONFIG = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}

st.set_page_config(page_title="Sign Language Recognition", page_icon="\U0001F91F", layout="wide")


# ----------------------------------------------------------------------------
# Model: local file if present, otherwise downloaded from Kaggle Models (cached)
# ----------------------------------------------------------------------------
def get_secret(name, default=""):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)


@st.cache_resource(show_spinner="Downloading the model from Kaggle and loading it...")
def load_model_and_classes():
    classes = json.load(open(CLASSES_PATH, encoding="utf-8"))
    if LOCAL_MODEL.exists():
        model_file, source = LOCAL_MODEL, "local file"
    else:
        handle = get_secret("KAGGLE_MODEL_HANDLE", DEFAULT_HANDLE)
        model_file = download_from_kaggle(handle, get_secret("KAGGLE_USERNAME"), get_secret("KAGGLE_KEY"))
        source = f"Kaggle: {handle}"
    return load_trained_model(model_file, n_classes=len(classes)), classes, source


try:
    model, classes, model_source = load_model_and_classes()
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
         "Compare both on a test clip and keep whichever works better.")
target_fps = st.sidebar.slider("Processing FPS", 8, 30, 15,
                               help="Used for uploaded videos (if resampling is on) and for the live webcam.")
trim_span = st.sidebar.checkbox(
    "Trim to hand-active span", value=True,
    help="Crop idle frames before/after the sign (recommended for live / free-form video).")
min_conf = st.sidebar.slider("Minimum confidence to show a sign", 0.0, 1.0, 0.40, 0.05)
st.sidebar.caption(f"Model source: {model_source}")
st.sidebar.caption("Bi-GRU + augmentation | 30 signs | test accuracy 72.4% (unseen signers)")

st.title("\U0001F91F Sign Language Recognition")
st.caption("Isolated sign classification from MediaPipe landmarks (30 ISLR signs). "
           "Colored skeleton = exactly the 48 landmarks the model sees: "
           "green = left hand, red = right hand, orange = shoulders/elbows/wrists.")


def top_k_frame(probs, k=5):
    idx = np.argsort(probs)[::-1][:k]
    return pd.DataFrame({"sign": [classes[i] for i in idx],
                         "probability": [float(probs[i]) for i in idx]}).set_index("sign")


# ----------------------------------------------------------------------------
# Tab 1: uploaded video
# ----------------------------------------------------------------------------
def run_upload(file_bytes, suffix):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_bytes)
    tmp.close()
    live_frame, live_status = st.empty(), st.empty()
    progress = st.progress(0.0, text="Extracting landmarks...")

    def on_frame(rgb, pts, frac):                      # live preview WITH landmarks while processing
        live_frame.image(rgb, channels="RGB", use_container_width=True)
        l, r = not np.isnan(pts[0, 0]), not np.isnan(pts[21, 0])
        live_status.caption(f"Left hand: {'detected' if l else 'missing'} | Right hand: {'detected' if r else 'missing'}")
        progress.progress(frac, text="Extracting landmarks...")

    try:
        frames_rgb, raw, out_fps = process_video(tmp.name, target_fps, resample, mirror, MAX_UPLOAD_FRAMES, on_frame)
    finally:
        os.unlink(tmp.name)
        progress.empty(); live_frame.empty(); live_status.empty()

    if len(raw) < 5:
        return {"error": "The video has fewer than 5 usable frames."}
    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    video_bytes = encode_mp4(frames_rgb, out_fps, out_path)
    os.unlink(out_path)

    used = trim_to_hand_span(raw) if trim_span else raw
    if used is None or len(used) < 5:
        return {"error": "No hands were detected in this video. Make sure your hands are visible.", "video": video_bytes}
    probs, X, T, masks = predict_probs(model, used)
    hand_frames = float((~np.isnan(raw[:, 0, 0]) | ~np.isnan(raw[:, 21, 0])).mean())
    return {"video": video_bytes, "probs": probs, "T": T, "n_frames": len(raw), "masks": masks, "hand_frames": hand_frames}


tab_upload, tab_live = st.tabs(["\U0001F4C1 Upload a video", "\U0001F3A5 Live webcam"])

with tab_upload:
    up = st.file_uploader("Upload a short video of ONE sign (a few seconds, upper body visible)",
                          type=["mp4", "mov", "avi", "mkv", "webm"])
    if up is not None and st.button("Run recognition", type="primary"):
        try:
            st.session_state["upload_result"] = run_upload(up.getvalue(), os.path.splitext(up.name)[1] or ".mp4")
        except Exception as e:
            st.session_state["upload_result"] = {"error": f"Could not process this video: {e}"}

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
    """Video thread: Holistic -> draw landmarks -> rolling buffer. A background thread predicts every 0.5 s."""

    def __init__(self, model, classes):
        self.model, self.classes = model, classes
        self.holistic = make_holistic()
        self.lock = threading.Lock()
        self.buffer = collections.deque(maxlen=200)
        self.last_buffered = 0.0
        self.result = {"label": None, "conf": 0.0, "probs": None, "note": "Show your hands to start"}
        self.mirror, self.fps, self.window_s, self.trim, self.min_conf = True, 15, 3.0, True, 0.4
        self._stop = threading.Event()
        threading.Thread(target=self._predict_loop, daemon=True).start()

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        if self.mirror:
            img = cv2.flip(img, 1)
        pts = extract_landmarks(self.holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        draw_landmarks(img, pts)

        now = time.time()
        if now - self.last_buffered >= 1.0 / self.fps:   # subsample the webcam to the processing frame rate
            self.last_buffered = now
            with self.lock:
                self.buffer.append(pts)

        with self.lock:
            r = dict(self.result)
        lines = [f"{r['label']}  {r['conf'] * 100:.0f}%"] if (r["label"] and r["conf"] >= self.min_conf) else [r["note"]]
        lines.append(f"L hand: {'on' if not np.isnan(pts[0, 0]) else 'off'}   R hand: {'on' if not np.isnan(pts[21, 0]) else 'off'}")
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
                if not (~np.isnan(raw[-5:, 0, 0]) | ~np.isnan(raw[-5:, 21, 0])).any():   # hands lowered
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
            except Exception as e:
                with self.lock:
                    self.result["note"] = f"error: {e}"

    def __del__(self):
        self._stop.set()


with tab_live:
    st.write("Click **START**, allow camera access, and perform a sign with your upper body visible. "
             "The prediction is computed on a sliding window of the last few seconds.")
    window_s = st.slider("Sliding window (seconds)", 1.5, 6.0, 3.0, 0.5)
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
            vp.mirror, vp.fps, vp.window_s, vp.trim, vp.min_conf = (not mirror), target_fps, window_s, trim_span, min_conf
            with vp.lock:
                probs = None if vp.result["probs"] is None else vp.result["probs"].copy()
            if probs is not None:
                live_chart.bar_chart(top_k_frame(probs), horizontal=True)
            else:
                live_chart.caption("No prediction yet - show your hands.")
        time.sleep(0.4)
