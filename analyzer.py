import os

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.io import wavfile


def generate_sample_engine_wav(filename="sample_idle.wav", rpm=800, inject_fault=True):
    sample_rate = 44100
    t = np.linspace(0, 3, sample_rate * 3, endpoint=False)
    firing_hz = (rpm / 60.0) * 2.0
    signal = (
        0.6 * np.sin(2 * np.pi * firing_hz * t)
        + 0.3 * np.sin(2 * np.pi * (firing_hz * 2) * t)
        + 0.15 * np.sin(2 * np.pi * (firing_hz * 4) * t)
    )
    if inject_fault:
        signal += 0.25 * np.sin(2 * np.pi * 3200 * t)
    signal += 0.05 * np.random.normal(size=t.shape)
    signal = np.int16((signal / np.max(np.abs(signal))) * 32767)
    wavfile.write(filename, sample_rate, signal)
    print(
        f"[+] Generated test audio: {filename} (Simulated {rpm} RPM, Fault={inject_fault})"
    )


def analyze_engine_audio(filename):
    sample_rate, data = wavfile.read(filename)
    if data.ndim > 1:
        data = data[:, 0]
    data = data.astype(np.float64) / np.max(np.abs(data))
    windowed = data * np.hanning(len(data))
    fft_magnitudes = np.abs(rfft(windowed))
    freqs = rfftfreq(len(windowed), 1.0 / sample_rate)

    low_band = (freqs >= 15) & (freqs <= 120)
    dominant_firing_hz = freqs[low_band][np.argmax(fft_magnitudes[low_band])]
    estimated_rpm = (dominant_firing_hz / 2.0) * 60.0

    high_band = (freqs >= 2000) & (freqs <= 6000)
    high_peak_mag = np.max(fft_magnitudes[high_band])
    high_peak_hz = freqs[high_band][np.argmax(fft_magnitudes[high_band])]
    baseline_noise = np.median(fft_magnitudes[high_band])
    anomaly_ratio = high_peak_mag / (baseline_noise + 1e-9)

    print("\n--- ENGINE ACOUSTIC FFT DIAGNOSTIC REPORT ---")
    print(f"File Analyzed      : {filename}")
    print(f"Firing Frequency   : {dominant_firing_hz:.2f} Hz")
    print(f"Estimated Idle RPM : {estimated_rpm:.0f} RPM")
    print(
        f"High-Freq Peak     : {high_peak_hz:.1f} Hz (Ratio: {anomaly_ratio:.1f}x baseline)"
    )
    if anomaly_ratio > 35:
        print(
            "STATUS             : [WARNING] High-frequency acoustic anomaly detected."
        )
    else:
        print("STATUS             : [NORMAL] Healthy acoustic harmonic profile.")


if __name__ == "__main__":
    test_file = "sample_idle.wav"
    if not os.path.exists(test_file):
        generate_sample_engine_wav(test_file, rpm=800, inject_fault=True)
    analyze_engine_audio(test_file)
