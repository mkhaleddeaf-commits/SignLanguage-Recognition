# Sign Language Recognition Web App

**Author:** Mohamed Khaled Khamis  
**Student ID:** 2204195

A Streamlit web application for the project’s 30-class isolated sign recognition model. It extracts hand/body landmarks from a short video using MediaPipe and feeds the resulting 64 × 195 sequence into the trained Bi-GRU model.

> Scope: one isolated sign per clip. This is not a continuous sign-language or sentence translator.

## Features

- **Upload a video**: while the video is processed, every frame is shown with the extracted landmarks
  (green = left hand, red = right hand, orange = shoulders/elbows/wrists, exactly the 48 points the model sees).
  The result page shows the annotated video, the top-5 predictions and a hand-detection timeline.
- **Live webcam**: landmarks are drawn on the live stream and the prediction updates every 0.5 s on a sliding window
  (uses `streamlit-webrtc`; the first start may need camera permission, and some networks need a TURN server).
- **Sidebar options**: mirror input, resample to a target FPS (or use the native FPS), trim idle frames around the sign,
  and a minimum confidence threshold.

## Code structure

- `app.py`: Streamlit UI, Kaggle/local model loading, video processing, live webcam
- `pipeline.py`: preprocessing copied from the notebook (hand masks, gap filling, normalization, 64 x 195 features)
- `landmarks.py`: MediaPipe Holistic extraction and landmark drawing

## Important architecture note

GitHub stores the source code; it does not keep a Python model server running. Deploy this repository using **Streamlit Community Cloud** (or another Python host). The app can load `models/final_bi_gru.keras` locally, or download the model from Kaggle Models if you configure a Kaggle model handle and credentials. Kaggle Notebooks themselves are not a permanent public inference API.

## 1. Get the trained model from Kaggle

In the Kaggle notebook, ensure the final artifact and class list exist:
- `final_bi_gru.keras`
- `classes.json`

Download both from the notebook’s **Output** files, or download the model artifact from Kaggle Models. Keep `classes.json` in the repository root. Put the model file at:

```text
models/final_bi_gru.keras
```

The model file is excluded by `.gitignore` to prevent accidentally pushing a large binary into GitHub. For deployment, either:
- configure the Kaggle download method below, or
- host the model file in an approved model-artifact store and adapt `load_model()`.

### Optional Kaggle download

If your model is publicly accessible or your Kaggle credentials can access it, configure these values in the Streamlit app’s **Secrets**:

```toml
KAGGLE_MODEL_HANDLE = "owner/model/keras/version"
KAGGLE_USERNAME = "your-kaggle-username"
KAGGLE_KEY = "your-kaggle-api-key"
```

Use the exact model handle shown by Kaggle; the example above is a placeholder. For a private model, create a Kaggle API token in your Kaggle account and store it only in Streamlit Secrets. Never commit credentials to GitHub. If KaggleHub cannot access the model handle, download the `.keras` file manually and use a supported model-hosting option instead.

## 2. Upload the code to GitHub

1. Create a new **public** GitHub repository, for example `sign-language-recognition-app`.
2. Extract this ZIP file on your computer.
3. Upload `app.py`, `classes.json`, `requirements.txt`, `runtime.txt`, `.gitignore`, and `README.md` to the repository.
4. Do **not** upload Kaggle API tokens or any private credentials.
5. If you choose to commit the model file directly, check GitHub’s current file-size limits first; for large files, use Git LFS or a model artifact host.

## 3. Deploy the website with Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app** and select your repository and branch.
3. Set the main file path to `app.py`.
4. Add the Kaggle secrets (if using Kaggle download) in the app’s **Advanced settings → Secrets**.
5. Deploy. The first start may take a few minutes while Python packages and the model load.
6. Streamlit will provide a public URL you can share.

GitHub Pages alone cannot run this Python/TensorFlow application. Use GitHub for source control and Streamlit Cloud for the live app.

## 4. Run locally

Use Python 3.11:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Without the model file or configured Kaggle model handle, the UI will start but inference will show a model-loading error.

## 5. Test carefully before presenting

The training notebook used pre-extracted Kaggle ISLR landmarks. This app extracts landmarks from user videos using MediaPipe Holistic. Even though the app follows the notebook’s point order, normalization, velocity, hand masks, and 64-frame / 195-feature format, the landmark extractor can differ from the dataset’s original pipeline. Test on several clips and compare results before treating the live demo as validated.

## Repository structure

```text
sign-language-recognition-app/
├── app.py
├── classes.json
├── requirements.txt
├── runtime.txt
├── README.md
└── models/
    └── final_bi_gru.keras   # local deployment only; ignored by Git by default
```
