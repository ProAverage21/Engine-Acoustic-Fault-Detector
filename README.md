# Engine Acoustic Fault AI (`engine-acoustic-fault-ai`)

A digital signal processing (DSP) and Fast Fourier Transform (FFT) diagnostic engine that analyzes internal combustion engine audio (`.wav`) to extract real-time firing RPM harmonics and detect early mechanical wear (valvetrain tick, injector wear, belt slip) before an ECU Check Engine Light triggers.

## Acoustic Spectrum Comparison
![FFT Comparison](fft_comparison.png)

## Quick Start
```bash
pip3 install numpy scipy matplotlib
python3 analyzer.py
python3 visualizer.py
```
