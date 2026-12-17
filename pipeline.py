"""
pipeline.py
Preprocessing copied 1:1 from the training notebook so that the app feeds the
model exactly the same kind of input it saw during training.

Notebook cells reproduced here:
  Cell 9  -> landmark layout (left hand, right hand, 6 pose points)
  Cell 16 -> hand masks, short-gap filling, shoulder normalisation
  Cell 22 -> fixed-length (L, 195) feature tensor (experiment A: no frame removal)
"""
import numpy as np

# ----------------------------------------------------------------------------
# Constants (same values as the notebook)
# ----------------------------------------------------------------------------
N_FEATURES = 195      # 48 points * 2 (x, y) + 48 * 2 velocity + 2 hand masks + 1 dt
SEQ_LEN = 64          # fixed length of dataset A

# Layout of one frame: (48, 3) -> 21 left hand + 21 right hand + 6 pose points
LEFT_HAND = slice(0, 21)
RIGHT_HAND = slice(21, 42)
L_SHOULDER, R_SHOULDER = 42, 43   # 44-47 = elbows and wrists

# Alphabetical class order = label index used in training (Cell 23)
CLASSES = sorted([
    "bee", "beside", "brother", "chocolate", "close", "frenchfries", "go",
    "goose", "grandma", "have", "head", "hot", "hungry", "listen", "mom",
    "nuts", "pencil", "pig", "pretty", "red", "say", "shhh", "sleepy",
    "stairs", "toy", "vacuum", "wait", "weus", "yellow", "yesterday",
])


# ----------------------------------------------------------------------------
# Cell 16: hand masks, gap filling, normalisation
# ----------------------------------------------------------------------------
def hand_masks(x):
    """(T, 2) array: column 0 = left hand detected, column 1 = right hand detected."""
    left = ~np.isnan(x[:, 0, 0])      # first landmark of the left hand
    right = ~np.isnan(x[:, 21, 0])    # first landmark of the right hand
    return np.stack([left, right], axis=1).astype(np.float32)


def fill_short_gaps(x, masks, max_gap=3):
    """Linearly interpolate a hand between two detected frames if <= max_gap frames are missing."""
    x, masks = x.copy(), masks.copy()
    for h, hand in enumerate([LEFT_HAND, RIGHT_HAND]):
        seen = np.flatnonzero(masks[:, h] > 0)           # frames where this hand is detected
        for a, b in zip(seen[:-1], seen[1:]):            # each pair of consecutive detected frames
            gap = b - a - 1
            if 0 < gap <= max_gap:
                w = (np.arange(a + 1, b) - a) / (b - a)  # interpolation weights
                x[a + 1:b, hand] = (1 - w)[:, None, None] * x[a, hand] + w[:, None, None] * x[b, hand]
                masks[a + 1:b, h] = 1.0                  # filled frames now count as detected
    return x, masks


def normalize_body(x):
    """Center on the mid-shoulder point and divide by the median shoulder width."""
    ls, rs = x[:, L_SHOULDER], x[:, R_SHOULDER]
    center = (ls + rs) / 2
    width = np.linalg.norm(ls[:, :2] - rs[:, :2], axis=1)
    scale = np.nanmedian(width)                          # ONE stable scale per sequence
    if not np.isfinite(scale) or scale < 1e-4:           # avoid dividing by ~0
        scale = 1.0
    return (x - center[:, None, :]) / scale


def preprocess_sequence(x, max_gap=3):
    """Raw (T, 48, 3) with NaN for missing points -> (features (T, 48, 3), masks (T, 2))."""
    masks = hand_masks(x)                       # 1. which hand is detected in each frame
    x, masks = fill_short_gaps(x, masks, max_gap)   # 2. fill short detection gaps
    x = normalize_body(x)                       # 3. remove position / camera distance
    x = np.nan_to_num(x, nan=0.0)               # 4. missing points -> 0 (mask says "absent")
    return x.astype(np.float32), masks


# ----------------------------------------------------------------------------
# Cell 22: build the (L, 195) model input (experiment A = no frame removal)
# ----------------------------------------------------------------------------
def build_sequence_features(feats, masks, L=SEQ_LEN):
    """Returns (array of shape (L, 195), real length before padding)."""
    keep = np.arange(len(feats))                 # no motion-based frame removal in the final model

    # If too long, compress to L evenly spaced frames
    if len(keep) > L:
        pick = np.linspace(0, len(keep) - 1, L).round().astype(int)
        keep = keep[pick]

    f = feats[keep][:, :, :2]                    # x and y only -> (T, 48, 2)
    m = masks[keep]                              # (T, 2)
    T = len(keep)

    # Velocity = change since the previous kept frame (first frame = 0)
    vel = np.zeros_like(f)
    vel[1:] = f[1:] - f[:-1]
    # A hand missing in either frame would create a fake jump -> velocity 0
    for h, hand in enumerate([LEFT_HAND, RIGHT_HAND]):
        both_seen = np.zeros(T, dtype=bool)
        both_seen[1:] = (m[1:, h] > 0) & (m[:-1, h] > 0)
        vel[~both_seen, hand] = 0

    # dt = original frames elapsed since the previous kept frame, scaled to 0..1
    dt = np.zeros(T, dtype=np.float32)
    dt[1:] = np.minimum(np.diff(keep), 10) / 10.0

    x = np.concatenate([f.reshape(T, -1), vel.reshape(T, -1), m, dt[:, None]], axis=1)

    # Zero padding at the end (the model has a Masking layer)
    out = np.zeros((L, N_FEATURES), dtype=np.float32)
    out[:T] = x
    return out, T


# ----------------------------------------------------------------------------
# App helpers (not in the notebook)
# ----------------------------------------------------------------------------
def trim_to_hand_span(raw, pad=3):
    """Crop a raw (T, 48, 3) sequence to the frames between the first and last hand detection.
    Useful for live / free-form video where idle frames surround the sign. Returns None if no hand."""
    vis = ~np.isnan(raw[:, 0, 0]) | ~np.isnan(raw[:, 21, 0])
    if not vis.any():
        return None
    idx = np.flatnonzero(vis)
    a, b = max(idx[0] - pad, 0), min(idx[-1] + pad + 1, len(raw))
    return raw[a:b]


def predict_probs(model, raw):
    """Raw (T, 48, 3) landmarks -> (class probabilities, model input X, real length, hand masks)."""
    feats, masks = preprocess_sequence(raw)
    X, T = build_sequence_features(feats, masks, SEQ_LEN)
    probs = np.asarray(model(X[None].astype(np.float32), training=False))[0]
    return probs, X, T, masks
