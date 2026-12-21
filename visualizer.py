import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.io import wavfile

from analyzer import generate_sample_engine_wav


def plot_acoustic_comparison():
    generate_sample_engine_wav("healthy_idle.wav", rpm=800, inject_fault=False)
    generate_sample_engine_wav("faulty_idle.wav", rpm=800, inject_fault=True)

    _fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    files = [
        (
            "healthy_idle.wav",
            "Healthy 4-Cylinder Engine Idle (800 RPM) - Clean Harmonics",
            "#2ecc71",
        ),
        (
            "faulty_idle.wav",
            "Faulty Engine Idle - High-Frequency Mechanical Anomaly @ 3,200 Hz",
            "#e74c3c",
        ),
    ]

    for ax, (fname, title, color) in zip(axes, files):
        sr, data = wavfile.read(fname)
        data = data.astype(np.float64) / np.max(np.abs(data))
        windowed = data * np.hanning(len(data))
        mags = np.abs(rfft(windowed))
        freqs = rfftfreq(len(windowed), 1.0 / sr)
        mask = freqs <= 5000
        ax.plot(freqs[mask], mags[mask], color=color, linewidth=1.2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("FFT Magnitude")
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel("Frequency (Hz)")
    plt.tight_layout()
    plt.savefig("fft_comparison.png", dpi=200)
    print("[+] Saved high-res diagnostic chart: fft_comparison.png")


if __name__ == "__main__":
    plot_acoustic_comparison()
