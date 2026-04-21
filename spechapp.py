import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
import wave
import tempfile
import pickle
import os
import time
import io
import csv
import json
from datetime import datetime
from urllib import request, error
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    import pyaudio
except ImportError:
    pyaudio = None

# Load .env values automatically (if python-dotenv installed)
if load_dotenv:
    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Emotion AI", layout="wide", page_icon="🎙️")

# -----------------------------
# STYLING
# -----------------------------
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, #1f2a44 0%, #0f172a 45%, #090d17 100%);
    color: #f8fafc;
}
.block-container {
    max-width: 1180px;
    padding-top: 2.8rem !important;
    padding-bottom: 1.5rem !important;
}
.main-title {
    font-size: 2.35rem;
    font-weight: 800;
    margin-bottom: 0.18rem;
    letter-spacing: 0.2px;
    line-height: 1.2;
    color: #e2e8f0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
    min-height: 2.8rem;
}
.subtitle {
    color: #94a3b8;
    margin-bottom: 1.15rem;
    font-size: 0.98rem;
}
.card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.20);
}
.section-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #dbeafe;
    margin: 0;
}
.metric-card {
    background: linear-gradient(135deg, rgba(56,189,248,0.18), rgba(99,102,241,0.18));
    border: 1px solid rgba(125, 211, 252, 0.35);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
}
.emotion-name {
    font-size: 1.5rem;
    font-weight: 700;
    color: #e2e8f0;
}
.confidence {
    color: #7dd3fc;
    font-weight: 600;
}
.timeline-table {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 12px;
    padding: 0.4rem 0.6rem;
}
.timeline-table table {
    width: 100%;
    border-collapse: collapse;
    color: #e2e8f0;
}
.timeline-table tr:hover td {
    background: rgba(51, 65, 85, 0.35);
}
.timeline-table th {
    text-align: left;
    color: #93c5fd;
    border-bottom: 1px solid rgba(148, 163, 184, 0.30);
    padding: 0.45rem;
    font-size: 0.92rem;
}
.timeline-table td {
    padding: 0.45rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 0.9rem;
}
.chat-note {
    color: #94a3b8;
    margin-bottom: 0.4rem;
}
.chat-box {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 12px;
    padding: 0.65rem 0.8rem;
    margin-bottom: 0.55rem;
}
.viz-card {
    background: rgba(2, 6, 23, 0.58);
    border: 1px solid rgba(71, 85, 105, 0.42);
    border-radius: 12px;
    padding: 0.35rem 0.5rem;
    margin-bottom: 0.65rem;
}
.chat-user {
    color: #93c5fd;
    font-weight: 700;
    margin-bottom: 0.25rem;
}
.chat-assistant {
    color: #34d399;
    font-weight: 700;
    margin-bottom: 0.25rem;
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(30, 41, 59, 0.70) !important;
    border: 1px dashed #64748b !important;
}
[data-testid="stFileUploaderDropzone"] * {
    color: #e2e8f0 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #cbd5e1 !important;
}
[data-testid="stFileUploaderFileName"] {
    color: #f8fafc !important;
}
h3 {
    color: #cbd5e1 !important;
}
button[kind="primary"] {
    border-radius: 10px !important;
}
.stDownloadButton > button,
.stButton > button {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #64748b !important;
    border-radius: 10px !important;
}
.stDownloadButton > button:hover,
.stButton > button:hover {
    background-color: #334155 !important;
    color: #ffffff !important;
    border: 1px solid #93c5fd !important;
}
.stDownloadButton > button:focus,
.stButton > button:focus {
    color: #ffffff !important;
    border: 1px solid #7dd3fc !important;
    box-shadow: 0 0 0 0.1rem rgba(125, 211, 252, 0.35) !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #64748b !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background-color: #334155 !important;
    color: #ffffff !important;
    border: 1px solid #93c5fd !important;
}
[data-testid="stFileUploaderDropzone"] button:focus {
    color: #ffffff !important;
    border: 1px solid #7dd3fc !important;
    box-shadow: 0 0 0 0.1rem rgba(125, 211, 252, 0.35) !important;
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] input {
    background-color: rgba(15, 23, 42, 0.92) !important;
    color: #f8fafc !important;
    border: 1px solid #64748b !important;
    border-radius: 10px !important;
}
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInput"] input::placeholder {
    color: #94a3b8 !important;
}
[data-testid="stChatInput"] button {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #64748b !important;
}
[data-testid="stChatInput"] button:hover {
    background-color: #334155 !important;
    border: 1px solid #93c5fd !important;
}
[data-testid="stTextInput"] input {
    background-color: rgba(15, 23, 42, 0.92) !important;
    color: #f8fafc !important;
    border: 1px solid #64748b !important;
    border-radius: 10px !important;
}
[data-testid="stTextInput"] input::placeholder {
    color: #94a3b8 !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.95), rgba(2, 6, 23, 0.95));
}
[data-testid="stSidebar"] * {
    color: #dbeafe !important;
}
[data-testid="stSidebar"] code {
    color: #e2e8f0 !important;
    background: rgba(51, 65, 85, 0.45) !important;
    border: 1px solid rgba(148, 163, 184, 0.35) !important;
    border-radius: 6px !important;
    padding: 0.05rem 0.3rem !important;
}
[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}
[data-testid="stMetricValue"] {
    color: #f8fafc !important;
}
.footer-note {
    margin-top: 1.2rem;
    text-align: center;
    color: #94a3b8;
    font-size: 0.82rem;
    border-top: 1px solid rgba(148, 163, 184, 0.20);
    padding-top: 0.7rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🎙️ Speech Emotion Recognition</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Analyze emotions from uploaded or live-recorded speech with model confidence insights.</div>',
    unsafe_allow_html=True
)

plt.style.use("dark_background")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    model_candidates = [
        "emotion_model_hybrid.h5",
        "emotion_model_hybrid-Copy1.h5",
        "emotion_model_hybrid.keras",
    ]
    for model_path in model_candidates:
        if os.path.exists(model_path):
            return tf.keras.models.load_model(model_path)
    return None

model = load_model()

if model is None:
    st.error(
        "Model file not found. Expected one of: "
        "emotion_model_hybrid.h5, emotion_model_hybrid-Copy1.h5, emotion_model_hybrid.keras"
    )
    st.info(
        "Train and export the model from trainspec.ipynb, then keep the model file in the project root."
    )
    st.stop()

with st.sidebar:
    st.header("Project Info")
    st.markdown("- Input: `.wav` audio")
    st.markdown("- Features: `40 MFCC`")
    st.markdown("- Sample rate: `22050 Hz`")
    st.markdown(f"- Classes: `{model.output_shape[-1]}`")
    st.divider()
    st.subheader("Demo Controls")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.success("Chat cleared.")
    with col_b:
        if st.button("Clear Timeline", use_container_width=True):
            st.session_state["prediction_history"] = []
            st.success("Timeline cleared.")
    if st.button("Reset All Session Data", use_container_width=True):
        for key in ["chat_history", "prediction_history", "last_emotion", "last_conf"]:
            st.session_state.pop(key, None)
        st.success("Session reset complete.")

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
elif os.path.exists("label_encoder.pkl"):
    label_encoder = pickle.load(open("label_encoder.pkl", "rb"))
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

def get_emotion_color(label):
    """
    Generate a stable color per emotion label.
    Works for any number of classes without hardcoding names.
    """
    palette = [
        "#22c55e", "#38bdf8", "#f97316", "#a78bfa", "#f43f5e",
        "#14b8a6", "#eab308", "#fb7185", "#34d399", "#60a5fa",
    ]
    idx = abs(hash(label.lower())) % len(palette)
    return palette[idx]

def animate_confidence_gauge(conf_percent):
    target = max(0, min(100, int(round(conf_percent))))
    progress = st.progress(0, text="Model Confidence")
    step_delay = 0.006 if target <= 70 else 0.004
    for i in range(target + 1):
        progress.progress(i, text=f"Model Confidence: {i}%")
        time.sleep(step_delay)

def build_report_files(source_label, emotion, conf, preds):
    labels = emo_list if len(preds) == len(emo_list) else [f"class_{i}" for i in range(len(preds))]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # TXT report
    txt_lines = [
        "Speech Emotion Recognition Report",
        f"Timestamp: {timestamp}",
        f"Source: {source_label}",
        f"Predicted Emotion: {emotion}",
        f"Confidence: {conf:.2f}%",
        "",
        "Class Probabilities:",
    ]
    for label, score in zip(labels, preds):
        txt_lines.append(f"- {label}: {score * 100:.2f}%")
    txt_content = "\n".join(txt_lines)

    # CSV report
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(["timestamp", "source", "predicted_emotion", "confidence_percent"])
    writer.writerow([timestamp, source_label, emotion, f"{conf:.2f}"])
    writer.writerow([])
    writer.writerow(["class_label", "probability_percent"])
    for label, score in zip(labels, preds):
        writer.writerow([label, f"{score * 100:.2f}"])

    return txt_content, csv_buffer.getvalue()

def build_pdf_report(source_label, emotion, conf, preds):
    labels = emo_list if len(preds) == len(emo_list) else [f"class_{i}" for i in range(len(preds))]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    pdf_buffer = io.BytesIO()
    with PdfPages(pdf_buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111)
        ax.axis("off")
        report_lines = [
            "Speech Emotion Recognition Report",
            "",
            f"Timestamp: {timestamp}",
            f"Source: {source_label}",
            f"Predicted Emotion: {emotion}",
            f"Confidence: {conf:.2f}%",
            "",
            "Class Probabilities:",
        ]
        for label, score in zip(labels, preds):
            report_lines.append(f"  - {label}: {score * 100:.2f}%")
        ax.text(0.05, 0.95, "\n".join(report_lines), va="top", fontsize=11, family="monospace")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig2, ax2 = plt.subplots(figsize=(8, 4.5))
        colors = ["#60a5fa" if label != emotion else "#22c55e" for label in labels]
        ax2.barh(labels, preds * 100, color=colors)
        ax2.set_xlabel("Confidence (%)")
        ax2.set_title("Emotion Probability Distribution")
        pdf.savefig(fig2, bbox_inches="tight")
        plt.close(fig2)

    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()

def openrouter_support_reply(api_key, model_name, emotion, user_message, include_metrics=False):
    endpoint = "https://openrouter.ai/api/v1/chat/completions"
    system_prompt = (
        "You are an empathetic assistant in a student speech-emotion project. "
        "Respond in 3 to 5 short lines. Be supportive and practical. "
        "Do not provide medical diagnosis. If distress seems severe, suggest trusted-person/professional help."
    )
    history = st.session_state.get("prediction_history", [])
    last_conf = st.session_state.get("last_conf", 0.0)
    last_source = history[-1]["source"] if history else "N/A"
    last_time = history[-1]["timestamp"].strftime("%H:%M:%S") if history else "N/A"

    if include_metrics:
        user_prompt = (
            "Prediction context from app:\n"
            f"- Detected emotion: {emotion}\n"
            f"- Confidence: {last_conf:.2f}%\n"
            f"- Source: {last_source}\n"
            f"- Last prediction time: {last_time}\n"
            f"- Timeline points currently stored: {len(history)}\n\n"
            f"User message: {user_message}\n\n"
            "Answer with exact values from context."
        )
    else:
        user_prompt = (
            f"Detected emotion context: {emotion}\n"
            f"User message: {user_message}\n\n"
            "Give supportive, practical advice without mentioning exact confidence/time/source/timeline "
            "unless the user explicitly asks for those metrics."
        )
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.6,
        "max_tokens": 220,
    }

    req = request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Speech Emotion Assistant",
        },
    )
    with request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()

def get_chatbot_response(emotion, user_message):
    history = st.session_state.get("prediction_history", [])
    last_conf = st.session_state.get("last_conf", 0.0)
    last_source = history[-1]["source"] if history else "N/A"
    last_time = history[-1]["timestamp"].strftime("%H:%M:%S") if history else "N/A"
    q = user_message.lower()

    # Deterministic answers for app-state questions
    asks_all_emotions = (
        ("emotion" in q or "emotions" in q)
        and (
            "all" in q
            or "both" in q
            or "every" in q
            or "list" in q
            or "table" in q
            or "timeline" in q
            or "stored" in q
            or "prediction" in q
            or "rn" in q
            or "right now" in q
            or "current" in q
        )
    ) or (
        ("tell me my emotion" in q or "tell me my emotions" in q or "what are my emotions" in q)
    )

    asks_timeline_rows = (
        ("timeline" in q or "table" in q)
        and any(k in q for k in ["all", "rows", "values", "stored", "points", "entries"])
    )

    metrics_query = any(k in q for k in ["confidence", "percentage", "%", "points", "prediction", "label", "source", "time"])

    if asks_all_emotions or asks_timeline_rows:
        if not history:
            return "No timeline entries are stored yet.", "app_state"
        recent = history[-10:]
        lines = []
        for idx, item in enumerate(recent, start=1):
            lines.append(
                f"{idx}. {item['emotion']} ({item['confidence']:.2f}%) at {item['timestamp'].strftime('%H:%M:%S')} [{item['source']}]"
            )
        return (
            "Emotions currently stored in timeline:\n- " + "\n- ".join(lines),
            "app_state",
        )

    if metrics_query:
        return (
            "From your latest prediction:\n"
            f"- Emotion: {emotion}\n"
            f"- Confidence: {last_conf:.2f}%\n"
            f"- Source: {last_source}\n"
            f"- Time: {last_time}\n"
            f"- Timeline points currently stored: {len(history)}",
            "app_state",
        )

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()
    if not api_key:
        return (
            "OpenRouter API key is missing. Set `OPENROUTER_API_KEY` in your environment and restart Streamlit.",
            "config",
        )
    try:
        reply = openrouter_support_reply(api_key, model_name, emotion, user_message, include_metrics=False)
        return reply, "openrouter"
    except (error.HTTPError, error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
        return (
            "I could not fetch a response from OpenRouter right now. Please check API key, model name, or network.",
            "error",
        )

def render_prediction(preds, y, sr, source_label):
    emotion = get_label(preds)
    conf = np.max(preds) * 100
    emotion_color = get_emotion_color(emotion)
    st.session_state["last_emotion"] = emotion
    st.session_state["last_conf"] = float(conf)
    st.session_state["last_prediction_time"] = datetime.now().strftime("%Y%m%d_%H%M%S")
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    st.session_state["prediction_history"].append(
        {
            "timestamp": datetime.now(),
            "emotion": emotion,
            "confidence": float(conf),
            "source": source_label,
        }
    )

    st.markdown(
        f"""
        <div class="metric-card">
            <div><strong>Prediction Source:</strong> {source_label}</div>
            <div class="emotion-name">Detected Emotion: <span style="color:{emotion_color};">{emotion}</span></div>
            <div class="confidence">Confidence: {conf:.2f}%</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    animate_confidence_gauge(conf)

    top_k = min(3, len(preds))
    top_idx = np.argsort(preds)[::-1][:top_k]
    top_labels = emo_list if len(preds) == len(emo_list) else [f"class_{i}" for i in range(len(preds))]

    st.markdown('<div class="card"><h3>Top Predictions</h3></div>', unsafe_allow_html=True)
    cols = st.columns(top_k)
    for i, idx in enumerate(top_idx):
        cols[i].metric(top_labels[idx], f"{preds[idx]*100:.2f}%")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="viz-card">', unsafe_allow_html=True)
        plot_waveform(y, sr)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="viz-card">', unsafe_allow_html=True)
        plot_frequency(y, sr)
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="viz-card">', unsafe_allow_html=True)
        plot_spectrogram(y, sr)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="viz-card">', unsafe_allow_html=True)
    plot_probabilities(preds)
    st.markdown('</div>', unsafe_allow_html=True)

    txt_report, csv_report = build_report_files(source_label, emotion, conf, preds)
    pdf_report = build_pdf_report(source_label, emotion, conf, preds)
    st.markdown('<div class="card"><h3>Export Report</h3></div>', unsafe_allow_html=True)
    export_col1, export_col2, export_col3 = st.columns(3)
    report_stamp = st.session_state.get("last_prediction_time", "latest")
    with export_col1:
        st.download_button(
            label="Download TXT Report",
            data=txt_report,
            file_name=f"emotion_report_{report_stamp}.txt",
            mime="text/plain",
            key="download_txt_report",
        )
    with export_col2:
        st.download_button(
            label="Download CSV Report",
            data=csv_report,
            file_name=f"emotion_report_{report_stamp}.csv",
            mime="text/csv",
            key="download_csv_report",
        )
    with export_col3:
        st.download_button(
            label="Download PDF Report",
            data=pdf_report,
            file_name=f"emotion_report_{report_stamp}.pdf",
            mime="application/pdf",
            key="download_pdf_report",
        )

# -----------------------------
# UI
# -----------------------------
tab_upload, tab_record = st.tabs(["📂 Upload Audio", "🎤 Record Audio"])

with tab_upload:
    st.markdown('<div class="card"><p class="section-title">Upload WAV File</p></div>', unsafe_allow_html=True)
    file = st.file_uploader("Drag and drop or browse file", type=["wav"], key="upload_wav")

    if file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(file.read())
            path = tmp.name

        st.audio(path)

        if st.button("Predict from Upload", type="primary"):
            preds, y, sr = predict(path)
            render_prediction(preds, y, sr, "Uploaded Audio")

with tab_record:
    st.markdown('<div class="card"><p class="section-title">Live Microphone Recording</p></div>', unsafe_allow_html=True)

    if pyaudio is None:
        st.warning("Live recording is disabled because PyAudio is not installed.")
        st.info("Install PyAudio to enable recording, or use the upload tab.")
    else:
        duration = st.selectbox("Select Recording Duration (seconds)", [5, 10, 15], key="record_duration")

        if st.button("Start Recording", type="primary"):
            with st.spinner("Recording in progress... Please speak clearly."):
                audio, RATE = live_waveform(duration)

            path = "recorded.wav"
            wf = wave.open(path, "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(RATE)
            wf.writeframes(audio)
            wf.close()

            st.audio(path)

            preds, y, sr = predict(path)
            render_prediction(preds, y, sr, "Live Recording")

st.markdown('<div class="card"><p class="section-title">Mood Timeline Dashboard</p></div>', unsafe_allow_html=True)
history = st.session_state.get("prediction_history", [])
if not history:
    st.info("No predictions yet. Run inference to see emotion trend over time.")
else:
    max_points = st.slider("Timeline points", min_value=5, max_value=100, value=30, step=5)
    selected = history[-max_points:]
    emotions_present = sorted({item["emotion"] for item in selected})
    emotion_to_y = {emo: idx for idx, emo in enumerate(emotions_present)}

    x_vals = [item["timestamp"] for item in selected]
    y_vals = [emotion_to_y[item["emotion"]] for item in selected]
    conf_vals = [item["confidence"] for item in selected]
    labels = [item["source"] for item in selected]

    fig_tl, ax_tl = plt.subplots(figsize=(11, 4))
    sizes = [40 + c * 1.5 for c in conf_vals]
    scatter = ax_tl.scatter(x_vals, y_vals, c=conf_vals, s=sizes, cmap="viridis", alpha=0.9)
    ax_tl.plot(x_vals, y_vals, color="#94a3b8", linewidth=1, alpha=0.7)
    ax_tl.set_yticks(list(emotion_to_y.values()))
    ax_tl.set_yticklabels(list(emotion_to_y.keys()))
    ax_tl.set_title("Emotion vs Time")
    ax_tl.set_xlabel("Timestamp")
    ax_tl.set_ylabel("Predicted Emotion")
    cbar = fig_tl.colorbar(scatter, ax=ax_tl)
    cbar.set_label("Confidence (%)")
    fig_tl.autofmt_xdate(rotation=30)
    st.pyplot(fig_tl)
    plt.close(fig_tl)

    with st.expander("Recent Predictions Table"):
        table_rows = []
        for item, source in zip(selected, labels):
            table_rows.append(
                {
                    "time": item["timestamp"].strftime("%H:%M:%S"),
                    "emotion": item["emotion"],
                    "confidence_%": f"{item['confidence']:.2f}",
                    "source": source,
                }
            )
        rows_html = "".join(
            [
                (
                    f"<tr>"
                    f"<td>{row['time']}</td>"
                    f"<td>{row['emotion']}</td>"
                    f"<td>{row['confidence_%']}</td>"
                    f"<td>{row['source']}</td>"
                    f"</tr>"
                )
                for row in table_rows[-12:]
            ]
        )
        st.markdown(
            f"""
            <div class="timeline-table">
                <table>
                    <thead>
                        <tr>
                            <th>Time</th>
                            <th>Emotion</th>
                            <th>Confidence %</th>
                            <th>Source</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows_html}
                    </tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown('<div class="card"><p class="section-title">Emotion-Aware Chat Assistant</p></div>', unsafe_allow_html=True)
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

last_emotion = st.session_state.get("last_emotion")
if not last_emotion:
    st.info("Run at least one prediction first. Chatbot will use detected emotion as context.")
else:
    st.caption(f"Current emotion context: {last_emotion} ({st.session_state.get('last_conf', 0):.2f}%)")
    st.markdown('<div class="chat-note">Ask for guidance, calming tips, or a small next step.</div>', unsafe_allow_html=True)
    for item in st.session_state["chat_history"]:
        role_class = "chat-user" if item["role"] == "user" else "chat-assistant"
        role_label = "You" if item["role"] == "user" else "Assistant"
        st.markdown(
            f"""
            <div class="chat-box">
                <div class="{role_class}">{role_label}</div>
                <div>{item['content']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with st.form("chat_form", clear_on_submit=True):
        msg_col, send_col = st.columns([6, 1])
        with msg_col:
            prompt = st.text_input(
                "Message",
                placeholder="Share how you feel...",
                label_visibility="collapsed",
            )
        with send_col:
            send_clicked = st.form_submit_button("Send", type="primary", use_container_width=True)
    if send_clicked and prompt.strip():
        prompt = prompt.strip()
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.spinner("Thinking..."):
            reply, _mode = get_chatbot_response(last_emotion, prompt)
        st.session_state["chat_history"].append({"role": "assistant", "content": reply})
        st.rerun()

st.markdown(
    '<div class="footer-note">Speech Emotion Recognition • Major Project Demo Interface</div>',
    unsafe_allow_html=True,
)