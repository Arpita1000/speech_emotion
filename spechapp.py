import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
import wave
import pyaudio
import tempfile
import pickle
import os
import time

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Emotion AI", layout="wide")
st.title("🎙️ Speech Emotion Recognition")

# -----------------------------
# DARK THEME
# -----------------------------
st.markdown("""
<style>
.stApp { background-color: #DBDB00; }
/* Upload box text (Drag & Drop + Browse files) */
[data-testid="stFileUploader"] * {
    color: blue !important;
}

/* Uploaded file name */
[data-testid="stFileUploaderFileName"] {
    color: black !important;
}

/* Optional: make upload box background darker */
[data-testid="stFileUploaderDropzone"] {
    background-color: #1e1e1e !important;
    border: 1px solid #444 !important;
}

</style>
""", unsafe_allow_html=True)

plt.style.use('dark_background')

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("emotion_model_hybrid-Copy1.h5")

model = load_model()

# -----------------------------
# LOAD SCALER
# -----------------------------
scaler = pickle.load(open("scaler.pkl", "rb")) if os.path.exists("scaler.pkl") else None

# -----------------------------
# LOAD LABEL ENCODER
# -----------------------------
if os.path.exists("label_encoder-Copy1.pkl"):
    label_encoder = pickle.load(open("label_encoder-Copy1.pkl", "rb"))
    emo_list = list(label_encoder.classes_)
    use_encoder = True
else:
    emo_list = [f"class_{i}" for i in range(model.output_shape[-1])]
    use_encoder = False

# -----------------------------
# PREPROCESS
# -----------------------------
def preprocess(file_path, max_len=200):
    y, sr = librosa.load(file_path, sr=22050)
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T

    if mfcc.shape[0] < max_len:
        mfcc = np.pad(mfcc, ((0, max_len - mfcc.shape[0]), (0, 0)))
    else:
        mfcc = mfcc[:max_len, :]

    if scaler:
        mfcc = scaler.transform(mfcc)

    return np.expand_dims(mfcc, axis=0), y, sr

# -----------------------------
# PLOTS (COMPACT)
# -----------------------------
def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(6,2))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title("Waveform")
    st.pyplot(fig)

def plot_spectrogram(y, sr):
    fig, ax = plt.subplots(figsize=(6,3))
    S = librosa.feature.melspectrogram(y=y, sr=sr)
    librosa.display.specshow(librosa.power_to_db(S), ax=ax)
    ax.set_title("Spectrogram")
    st.pyplot(fig)

def plot_frequency(y, sr):
    fig, ax = plt.subplots(figsize=(6,2))
    fft = np.abs(np.fft.fft(y))
    freq = np.fft.fftfreq(len(fft), 1/sr)
    ax.plot(freq[:len(freq)//2], fft[:len(fft)//2])
    ax.set_title("Frequency")
    st.pyplot(fig)

def plot_probabilities(preds):
    fig, ax = plt.subplots(figsize=(6,3))
    labels = emo_list if len(preds)==len(emo_list) else [f"class_{i}" for i in range(len(preds))]
    ax.barh(labels, preds)
    ax.set_title("Confidence")
    st.pyplot(fig)

# -----------------------------
# LIVE WAVEFORM
# -----------------------------
def live_waveform(duration):
    RATE = 22050
    CHUNK = 1024

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1,
                    rate=RATE, input=True,
                    frames_per_buffer=CHUNK)

    placeholder = st.empty()
    buffer = np.zeros(RATE)

    frames = []

    for _ in range(int(RATE/CHUNK*duration)):
        data = stream.read(CHUNK)
        frames.append(data)

        chunk = np.frombuffer(data, dtype=np.int16)
        buffer = np.roll(buffer, -len(chunk))
        buffer[-len(chunk):] = chunk

        fig, ax = plt.subplots(figsize=(6,2))
        ax.plot(buffer)
        ax.set_ylim(-30000,30000)
        ax.axis('off')

        placeholder.pyplot(fig)
        time.sleep(0.01)

    stream.stop_stream()
    stream.close()
    p.terminate()

    return b''.join(frames), RATE

# -----------------------------
# PREDICT
# -----------------------------
def predict(file_path):
    x,y,sr = preprocess(file_path)
    preds = model.predict(x)[0]
    return preds, y, sr

def get_label(preds):
    idx = np.argmax(preds)
    return label_encoder.inverse_transform([idx])[0] if use_encoder else f"class_{idx}"

# -----------------------------
# UI
# -----------------------------
st.subheader("📂 Upload Audio")
file = st.file_uploader("Upload WAV", type=["wav"])

if file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(file.read())
        path = tmp.name

    st.audio(path)

    if st.button("Predict Upload"):
        preds,y,sr = predict(path)

        emotion = get_label(preds)
        conf = np.max(preds)*100

        st.success(f"🎯 {emotion} ({conf:.2f}%)")

        col1,col2 = st.columns(2)
        with col1:
            plot_waveform(y,sr)
            plot_frequency(y,sr)
        with col2:
            plot_spectrogram(y,sr)

        plot_probabilities(preds)

# -----------------------------
# RECORD SECTION
# -----------------------------
st.subheader("🎤 Record Audio")

duration = st.selectbox("Select Duration", [5,10,15])

if st.button("Start Recording"):
    audio, RATE = live_waveform(duration)

    path = "recorded.wav"
    wf = wave.open(path,'wb')
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(RATE)
    wf.writeframes(audio)
    wf.close()

    st.audio(path)

    preds,y,sr = predict(path)

    emotion = get_label(preds)
    conf = np.max(preds)*100

    st.success(f"🎯 {emotion} ({conf:.2f}%)")

    col1,col2 = st.columns(2)
    with col1:
        plot_waveform(y,sr)
        plot_frequency(y,sr)
    with col2:
        plot_spectrogram(y,sr)

    plot_probabilities(preds)