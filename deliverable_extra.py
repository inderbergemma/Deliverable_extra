"""
Deliverable Extra: Modelling mass-spring oscillations

1. Solve 2x'' + 200x = 0 exactly with sympy
2. Find the main frequencies in a noisy sensor signal (FFT)
3. Remove the 60 Hz interference with a low-pass filter
4. Plot the results
"""

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt, find_peaks
from generate_data import simulate_sensor

# Exact symbolic solution (sympy)

m = 2      # kg
k = 200    # N/m

t = sp.symbols("t", positive=True, real=True)
x = sp.Function("x")(t)

ode = sp.Eq(m * x.diff(t, 2) + k * x, 0)
initial_conditions = {x.subs(t, 0): sp.Rational(3, 2), x.diff(t).subs(t, 0): 0}

solution = sp.dsolve(ode, x, ics=initial_conditions)
print("x(t) =", solution.rhs)

x_exact_fn = sp.lambdify(t, solution.rhs, modules="numpy")

omega0 = np.sqrt(k / m)       # rad/s
f0 = omega0 / (2 * np.pi)     # Hz

# Frequency-domain diagnosis (scipy.fft)

t_num, raw_signal, clean_signal, fs = simulate_sensor(x_exact_fn)

N = len(raw_signal)
freqs = rfftfreq(N, 1 / fs)
amplitude = 2 / N * np.abs(rfft(raw_signal))

# find_peaks finds each peak only once. Plain argsort could pick two neighbouring points from the same peak, 
# because 1.59 Hz falls between two frequency steps and spreads out a little (spectral leakage).
peaks, _ = find_peaks(amplitude)
two_highest = np.sort(peaks[np.argsort(amplitude[peaks])[-2:]])
f_peaks = freqs[two_highest]

# Frequency step: the distance between the frequencies the FFT can show (0.2 Hz here). 
# A peak matches if it is less than one step away from the expected frequency.
df = fs / N

print(f"Dominant frequencies: {f_peaks[0]:.2f} Hz and {f_peaks[1]:.2f} Hz")
print(f"Peak 1 matches f0 = {f0:.2f} Hz: {abs(f_peaks[0] - f0) < df}")
print(f"Peak 2 matches the 60 Hz interference: {abs(f_peaks[1] - 60) < df}")

# Low-pass filtering and error reduction (scipy.signal)

cutoff = 10  # Hz

b, a = butter(4, cutoff, btype="low", fs=fs)
recovered_signal = filtfilt(b, a, raw_signal)   # zero-phase: no time delay

rmse_before = np.sqrt(np.mean((raw_signal - clean_signal) ** 2))
rmse_after = np.sqrt(np.mean((recovered_signal - clean_signal) ** 2))

print(f"RMSE before filtering: {rmse_before:.4f} m")
print(f"RMSE after filtering:  {rmse_after:.4f} m")

# Visualization

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].plot(t_num, raw_signal)
axes[0].set_title("Raw signal (before filtering)")
axes[0].set_xlabel("Time [s]")
axes[0].set_ylabel("Displacement [m]")

axes[1].plot(freqs, amplitude)
axes[1].axvline(cutoff, color="black", linestyle="--", label="10 Hz cutoff")
axes[1].plot(f_peaks, amplitude[two_highest], "o", color="red", label="Dominant peaks")
for f, A in zip(f_peaks, amplitude[two_highest]):
    axes[1].annotate(f"{f:.2f} Hz", (f, A), xytext=(6, 0), textcoords="offset points")
axes[1].set_xlim(0, 100)
axes[1].set_title("Amplitude spectrum")
axes[1].set_xlabel("Frequency [Hz]")
axes[1].set_ylabel("Amplitude [m]")
axes[1].legend()

first_2_sec = t_num <= 2
axes[2].plot(t_num[first_2_sec], raw_signal[first_2_sec], alpha=0.4, label="raw_signal")
axes[2].plot(t_num[first_2_sec], recovered_signal[first_2_sec], linewidth=2, label="recovered_signal")
axes[2].plot(t_num[first_2_sec], clean_signal[first_2_sec], "k--", label="clean_signal")
axes[2].set_title("Comparison, t in [0, 2] s")
axes[2].set_xlabel("Time [s]")
axes[2].set_ylabel("Displacement [m]")
axes[2].legend()

plt.tight_layout()
plt.show()