"""
video_utils.py
Reads an uploaded video, extracts landmarks frame by frame, draws them, and encodes the annotated video.
Kept free of Streamlit calls so it can be tested on its own; the UI passes an `on_frame` callback.
"""
import cv2
import imageio.v2 as imageio
import numpy as np

from landmarks import draw_landmarks, draw_text, extract_landmarks, make_holistic


def resize_even(frame, max_w=640):
    """Downscale (keep aspect ratio) and force even width/height, which H.264 requires."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_w / w)
    nw, nh = max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)
    return cv2.resize(frame, (nw, nh)) if (nw, nh) != (w, h) else frame


def process_video(path, target_fps=15, resample=True, mirror=False, max_frames=300, on_frame=None):
    """Extract landmarks from every sampled frame.

    Returns (annotated RGB frames, raw landmarks (T, 48, 3) with NaN for missing points, output fps).
    `on_frame(rgb, pts, progress)` is called after every processed frame (used to show the live preview).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open this video file.")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or src_fps > 240:
        src_fps = 30.0
    step = max(1, int(round(src_fps / target_fps))) if resample else 1   # keep every `step`-th frame
    out_fps = src_fps / step
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    frames_rgb, raw_seq, idx = [], [], 0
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
                draw_text(frame, [f"frame {len(raw_seq) + 1}",
                                  f"L hand: {'on' if left_on else 'off'}   R hand: {'on' if right_on else 'off'}"])
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames_rgb.append(rgb)
                raw_seq.append(pts)
                if on_frame:
                    on_frame(rgb, pts, min(idx / total, 1.0))
                if len(raw_seq) >= max_frames:
                    break
            idx += 1
    cap.release()
    raw = np.stack(raw_seq) if raw_seq else np.zeros((0, 48, 3), np.float32)
    return frames_rgb, raw, out_fps


def encode_mp4(frames_rgb, fps, out_path):
    """Write the annotated frames as an H.264 mp4 (plays in every browser) and return the bytes."""
    with imageio.get_writer(out_path, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1) as w:
        for f in frames_rgb:
            w.append_data(f)
    with open(out_path, "rb") as fh:
        return fh.read()
