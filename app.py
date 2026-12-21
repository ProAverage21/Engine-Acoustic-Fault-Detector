import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from scipy.io import wavfile
import io

st.set_page_config(
    page_title="Engine Acoustic AI",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="auto",
)

# Apple SF Pro Typography + Responsive Mobile/Tablet CSS
st.markdown(
    """
    <style>
    @import url('https://googleapis.com');

    html, body, [class*="css"], .stMarkdown, .stMetric, button, input, select {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", sans-serif !important;
        -webkit-font-smoothing: antialiased;
        letter-spacing: -0.015em;
    }

    h1 {
        font-weight: 700 !important;
        letter-spacing: -0.035em !important;
        font-size: clamp(1.75rem, 4vw, 2.35rem) !important;
    }

    h2, h3 {
        font-weight: 600 !important;
        letter-spacing: -0.025em !important;
    }

    /* Frosted Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.16);
        border-radius: 18px;
        padding: 16px 18px;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        margin-bottom: 8px;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        opacity: 0.72;
        text-transform: uppercase;
        letter-spacing: 0.04em !important;
    }

    div[data-testid="stMetricValue"] {
        font-size: clamp(1.35rem, 3.2vw, 1.75rem) !important;
        font-weight: 600 !important;
        letter-spacing: -0.03em !important;
    }

    /* Pill-shaped Touch-Friendly Buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 999px !important;
        font-weight: 500 !important;
        padding: 0.6rem 1.35rem !important;
        min-height: 44px !important;
        border: 1px solid rgba(128, 128, 128, 0.25) !important;
        transition: all 0.2s ease !important;
    }

    /* Tablet & Mobile Breakpoints */
    @media (max-width: 900px) {
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            padding-top: 1.5rem !important;
        }
        div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.5rem !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            flex: 1 1 calc(50% - 0.5rem) !important;
            min-width: calc(50% - 0.5rem) !important;
        }
    }

    @media (max-width: 520px) {
        .stButton > button, .stDownloadButton > button {
            width: 100% !important;
        }
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.15);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Engine Acoustic AI")
st.caption(
    "Precision Fast Fourier Transform (FFT) harmonic & mechanical anomaly diagnostics for internal combustion engines."
)

st.sidebar.header("Diagnostics")
mode = st.sidebar.radio("Audio Source", ["Live Engine Simulator", "Upload .WAV Recording"])
threshold = st.sidebar.slider("Sensitivity Threshold (× Noise Floor)", 10, 60, 30, step=5)


def synthesize_audio(rpm, cylinders, inject_fault, fault_freq, fault_severity):
    sr = 44100
    t = np.linspace(0, 3, sr * 3, endpoint=False)
    firing_hz = (rpm / 60.0) * (cylinders / 2.0)
    signal = (
        0.65 * np.sin(2 * np.pi * firing_hz * t)
        + 0.30 * np.sin(2 * np.pi * (firing_hz * 2) * t)
        + 0.15 * np.sin(2 * np.pi * (firing_hz * 3) * t)
    )
    if inject_fault:
        signal += fault_severity * np.sin(2 * np.pi * fault_freq * t)
    signal += 0.04 * np.random.normal(size=t.shape)
    signal = np.int16((signal / np.max(np.abs(signal))) * 32767)
    buf = io.BytesIO()
    wavfile.write(buf, sr, signal)
    buf.seek(0)
    return sr, signal, buf


if mode == "Live Engine Simulator":
    cylinders = st.sidebar.selectbox(
        "Engine Configuration", [4, 6, 8, 12], index=0, format_func=lambda x: f"{x}-Cylinder"
    )
    rpm = st.sidebar.slider("Engine Speed (RPM)", 650, 9500, 850, step=50)
    inject_fault = st.sidebar.toggle("Simulate Mechanical Anomaly", value=True)
    fault_freq = st.sidebar.slider("Fault Frequency (Hz)", 1500, 5500, 3200, step=100)
    fault_severity = st.sidebar.slider("Fault Amplitude", 0.05, 0.50, 0.25, step=0.05)

    sr, raw_data, audio_buf = synthesize_audio(rpm, cylinders, inject_fault, fault_freq, fault_severity)
    c_play, c_dl = st.columns([3, 1])
    with c_play:
        st.subheader("Acoustic Capture")
        st.audio(audio_buf, format="audio/wav")
    with c_dl:
        st.download_button("Export .WAV", data=audio_buf, file_name="engine_sample.wav", mime="audio/wav")
else:
    cylinders = st.sidebar.selectbox(
        "Engine Cylinders", [4, 6, 8, 12], index=0, format_func=lambda x: f"{x}-Cylinder"
    )
    uploaded = st.file_uploader("Drop a 16-bit PCM .WAV engine recording", type=["wav"])
    if uploaded is None:
        st.info("Tap the top-left arrow on mobile/tablet to open **Diagnostics** or upload a `.wav` clip.")
        st.stop()
    sr, raw_data = wavfile.read(uploaded)
    if raw_data.ndim > 1:
        raw_data = raw_data[:, 0]
    st.audio(uploaded, format="audio/wav")

# Perform FFT Signal Processing
data = raw_data.astype(np.float64) / (np.max(np.abs(raw_data)) + 1e-9)
windowed = data * np.hanning(len(data))
fft_mags = np.abs(rfft(windowed))
freqs = rfftfreq(len(windowed), 1.0 / sr)

low_band = (freqs >= 15) & (freqs <= 450)
dom_hz = freqs[low_band][np.argmax(fft_mags[low_band])]
est_rpm = (dom_hz / (cylinders / 2.0)) * 60.0

high_band = (freqs >= 1500) & (freqs <= 6000)
high_peak_mag = np.max(fft_mags[high_band])
high_peak_hz = freqs[high_band][np.argmax(fft_mags[high_band])]
baseline_noise = np.median(fft_mags[high_band])
anomaly_ratio = high_peak_mag / (baseline_noise + 1e-9)

st.divider()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Firing Frequency", f"{dom_hz:.1f} Hz")
col2.metric("Estimated Speed", f"{est_rpm:,.0f} RPM")
col3.metric("High-Freq Peak", f"{high_peak_hz:,.0f} Hz", f"{anomaly_ratio:.1f}× baseline")

if anomaly_ratio > threshold:
    col4.metric("System Status", "Anomaly", "Inspect Hardware", delta_color="inverse")
    st.warning(
        f"**Acoustic Anomaly Detected at {high_peak_hz:,.0f} Hz** ({anomaly_ratio:.1f}× noise floor). "
        "Inspect accessory belt tension, injector tick, or valvetrain clearances."
    )
else:
    col4.metric("System Status", "Nominal", "Clean Harmonics")
    st.success("**Nominal Acoustic Profile:** Firing harmonics are balanced with no abnormal high-frequency resonance.")

# Responsive Minimalist Plots
plt.rcParams["font.sans-serif"] = ["SF Pro Display", "Helvetica Neue", "Arial"]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.6))
fig.patch.set_alpha(0.0)

for ax in (ax1, ax2):
    ax.patch.set_alpha(0.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_alpha(0.25)
    ax.spines["bottom"].set_alpha(0.25)
    ax.tick_params(colors="#8e8e93", labelsize=8.5)
    ax.xaxis.label.set_color("#8e8e93")
    ax.yaxis.label.set_color("#8e8e93")
    ax.title.set_color("#8e8e93")
    ax.grid(True, linestyle="--", alpha=0.18)

t_axis = np.linspace(0, len(data) / sr, len(data))
ax1.plot(t_axis[:2000], data[:2000], color="#007AFF", linewidth=1.3)
ax1.set_title("TIME-DOMAIN WAVEFORM (45 MS WINDOW)", loc="left", fontsize=9, fontweight="bold")
ax1.set_ylabel("Amplitude")

mask = freqs <= 6000
spectrum_color = "#FF3B30" if anomaly_ratio > threshold else "#34C759"
ax2.plot(freqs[mask], fft_mags[mask], color=spectrum_color, linewidth=1.4)
ax2.axvspan(1500, 6000, color="#FF9500", alpha=0.07, label="Mechanical Watch Band (1.5–6 kHz)")
ax2.set_title("FFT FREQUENCY SPECTRUM (0 – 6,000 HZ)", loc="left", fontsize=9, fontweight="bold")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Magnitude")
ax2.legend(frameon=False, labelcolor="#8e8e93", fontsize=8.5)

plt.tight_layout()
st.pyplot(fig, use_container_width=True)
