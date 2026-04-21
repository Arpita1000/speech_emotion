# Speech Emotion Recognition

This project includes:

- `trainspec.ipynb` to train/export the model and preprocessing artifacts.
- `spechapp.py` Streamlit app for inference (upload `.wav`, optional live recording).

## 1) Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

## 2) Install dependencies

```powershell
pip install -r requirements.txt
```

Optional (for live microphone recording in app):

```powershell
pip install pyaudio
```

If `pyaudio` install fails on Windows, the app still works with uploaded WAV files.

## 3) Train and export model artifacts

Open and run `trainspec.ipynb` end-to-end so these files are created in project root:

- `emotion_model_hybrid.h5` (or `.keras`)
- `scaler.pkl`
- `label_encoder.pkl`

### Train directly from terminal (no Jupyter browser)

You can run notebook training headlessly from VS Code terminal:

```powershell
python train_terminal.py --data-path ".\archive"
```

Optional custom arguments:

```powershell
python train_terminal.py --notebook "trainspec.ipynb" --data-path ".\archive" --output "trainspec.executed.ipynb"
```

## 4) Run the app

```powershell
streamlit run spechapp.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

## Notes

- If model file is missing, the app now shows a clear error and exits safely.
- App accepts either `label_encoder.pkl` or `label_encoder-Copy1.pkl`.
