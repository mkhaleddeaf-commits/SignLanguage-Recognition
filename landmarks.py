"""
landmarks.py
MediaPipe Holistic extraction + drawing of the landmarks the model actually uses
(21 points per hand + shoulders, elbows, wrists).
"""
import cv2
import numpy as np
import mediapipe as mp

mp_holistic = mp.solutions.holistic
mp_hands = mp.solutions.hands

POSE_KEEP = [11, 12, 13, 14, 15, 16]   # shoulders, elbows, wrists (MediaPipe Pose numbering)

# Connections written with indices of the 48-point array: [0:21] left hand, [21:42] right hand, [42:48] pose
LEFT_CONNS = [(a, b) for a, b in mp_hands.HAND_CONNECTIONS]
RIGHT_CONNS = [(a + 21, b + 21) for a, b in mp_hands.HAND_CONNECTIONS]
POSE_CONNS = [(42, 43), (42, 44), (44, 46), (43, 45), (45, 47)]

# BGR colours
COL_LEFT, COL_RIGHT, COL_POSE = (80, 220, 80), (60, 60, 255), (255, 170, 40)


def make_holistic():
    """Same extractor family used to build the Google ISLR dataset (MediaPipe Holistic)."""
    return mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def extract_landmarks(results):
    """Holistic results -> (48, 3) array in the training order (left hand, right hand, pose).
    Points that were not detected stay NaN, exactly like the raw ISLR parquet files."""
    out = np.full((48, 3), np.nan, dtype=np.float32)
    if results.left_hand_landmarks:
        out[0:21] = [[p.x, p.y, p.z] for p in results.left_hand_landmarks.landmark]
    if results.right_hand_landmarks:
        out[21:42] = [[p.x, p.y, p.z] for p in results.right_hand_landmarks.landmark]
    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        out[42:48] = [[lm[i].x, lm[i].y, lm[i].z] for i in POSE_KEEP]
    return out


def _draw_group(img, pts, conns, indices, color):
    h, w = img.shape[:2]
    for a, b in conns:
        pa, pb = pts[a], pts[b]
        if np.isnan(pa[0]) or np.isnan(pb[0]):
            continue
        cv2.line(img, (int(pa[0] * w), int(pa[1] * h)), (int(pb[0] * w), int(pb[1] * h)),
                 color, 2, cv2.LINE_AA)
    for i in indices:
        p = pts[i]
        if not np.isnan(p[0]):
            cv2.circle(img, (int(p[0] * w), int(p[1] * h)), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(p[0] * w), int(p[1] * h)), 3, color, -1, cv2.LINE_AA)


def draw_landmarks(img, pts):
    """Draw the 48 landmarks used by the model on a BGR image (in place)."""
    _draw_group(img, pts, LEFT_CONNS, range(0, 21), COL_LEFT)
    _draw_group(img, pts, RIGHT_CONNS, range(21, 42), COL_RIGHT)
    _draw_group(img, pts, POSE_CONNS, range(42, 48), COL_POSE)
    return img


def draw_text(img, lines, origin=(10, 24), color=(255, 255, 255)):
    """Small readable HUD text with a dark outline."""
    x, y = origin
    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        y += 24
    return img
