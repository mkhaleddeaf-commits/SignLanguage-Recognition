# Sign Language Recognition Web App

**Author:** Mohamed Khaled Khamis | **Student ID:** 2204195

Streamlit app for the project's 30-sign isolated sign recognition model (MediaPipe landmarks + Bi-GRU, 72.4% test accuracy on unseen signers).

- **Upload a video**: every frame is shown with the extracted landmarks while it is processed, then you get the annotated video, top-5 predictions and a hand-detection timeline.
- **Live webcam**: landmarks drawn on the live stream, prediction updated every 0.5 s on a sliding window.
- Scope: one isolated sign per clip (not continuous signing or sentences).

## How the model is loaded

On first start the app downloads the model from **Kaggle Models** (`mkhaleddeaf/sign-language-bigru/Keras/default/1`) with `kagglehub`, then loads it.
The app rebuilds the Bi-GRU architecture in code and loads **only the weights** from the downloaded file, so it works whatever Keras version
the Kaggle notebook used (a plain `load_model()` fails when the versions differ).

To use another Kaggle model version, or a private model, add this in Streamlit Cloud -> Settings -> Secrets:

```toml
KAGGLE_MODEL_HANDLE = "owner/model/framework/variation/version"
KAGGLE_USERNAME = "your-username"   # only for private models
KAGGLE_KEY = "your-api-key"         # only for private models
```

For a local run you may instead put the file at `models/final_bi_gru.keras` (ignored by Git).

## Deploy

1. Upload all files of this repository to GitHub (keep `packages.txt` and `requirements.txt`).
2. https://share.streamlit.io -> Create app -> pick the repo, branch `main`, main file `app.py`, Python 3.11.
3. After changing `requirements.txt`, use **Manage app -> Reboot app**.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI: upload tab, live webcam tab, sidebar settings |
| `model_loader.py` | Kaggle download + architecture rebuild + weights loading |
| `video_utils.py` | Video reading, landmark extraction/drawing, annotated mp4 |
| `pipeline.py` | Preprocessing copied from the notebook (hand masks, gap filling, normalization, 64 x 195 features) |
| `landmarks.py` | MediaPipe Holistic extraction and drawing |
| `classes.json` | The 30 class names (alphabetical = training label order) |
| `requirements.txt`, `packages.txt`, `runtime.txt` | Pinned Python packages, system libraries (OpenCV), Python version |

## Notes

- The app extracts landmarks from video with MediaPipe Holistic, while training used pre-extracted ISLR landmarks, so test on several clips.
- Sidebar options: mirror input, resample FPS (or native FPS), trim idle frames, minimum confidence.
- Do not commit Kaggle credentials; use Streamlit Secrets.
