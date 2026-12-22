"""
Experiment: One Detector, Three Kinds of Noise

Runs the STFT band-power detector under white, pink and sine-based noise with
everything else held fixed, so the three can be compared directly. Prints the
AUC table and saves the first two figures in the README.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from src.eeg.analysis.noise import MAX_SHIFT, generate_clean_eeg_noise, generate_pink_noise
from src.eeg.analysis.roc_analysis import run_eeg_wavelet_experiments
from src.eeg.synthetic.wavelet_generation import generate_wavelet_signal
from src.sequences.ngram import get_ngram_sequence_simple

DURATION, SAMPLING_RATE = 3.333, 250
FREQUENCIES = [2, 6, 10, 20, 40]
AMPLITUDES = [1.0, 0.8, 0.6, 0.4, 0.3]
WAVE_NAMES = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
FREQ_BOUNDARIES = [0, 4, 8, 12, 30, 100]
NOISE_LEVELS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
NOISE_TYPES = {
    "White noise": np.random.randn,
    "Pink noise": generate_pink_noise,
    "Sine-based noise": lambda n: generate_clean_eeg_noise(n, np.random.randint(MAX_SHIFT)),
}
FIGURES = Path("figures")
INK, MUTED = "#0b0b0b", "#52514e"

np.random.seed(0)
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"text.color": INK, "axes.titlesize": 12, "axes.titlelocation": "left"})

# --- Figure 1: the same five bursts, clean and buried in noise ---
bursts = [0, 2, 4, 1, 3]
clean = generate_wavelet_signal(bursts, FREQUENCIES, AMPLITUDES, DURATION, SAMPLING_RATE)
seconds = np.arange(len(clean)) / SAMPLING_RATE
fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, layout="constrained")
axes[0].plot(seconds, clean, color="#2370cd", linewidth=0.9)
axes[0].set(title="The simulated signal: five bursts, one from each band", ylim=(-1.2, 1.55))
for i, token in enumerate(bursts):
    axes[0].text((i + 0.5) * DURATION, 1.2, f"{WAVE_NAMES[token]}, {FREQUENCIES[token]} Hz",
                 ha="center", color=MUTED, fontsize=10)
axes[1].plot(seconds, clean + np.random.randn(len(clean)), color=MUTED, linewidth=0.5)
axes[1].set(title="The same signal with white noise added (level 1)", xlabel="Seconds", xlim=(0, seconds[-1]))
for ax in axes:
    ax.set_yticks([])
    ax.spines[["top", "left", "right"]].set_visible(False)
fig.savefig(FIGURES / "signal.png", dpi=200)

# --- Figure 2: detection score for every band, noise level and noise type ---
blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, layout="constrained")
for ax, (name, noise_fn) in zip(axes, NOISE_TYPES.items()):
    results = run_eeg_wavelet_experiments(
        NOISE_LEVELS, FREQUENCIES, AMPLITUDES, WAVE_NAMES, FREQ_BOUNDARIES,
        n_tokens=5, seqlen=100, duration=DURATION, sampling_rate=SAMPLING_RATE,
        generate_wavelet_signal_fn=generate_wavelet_signal,
        get_ngram_sequence_fn=get_ngram_sequence_simple,
        n_repeats=10, generate_noise_fn=noise_fn,
    )
    auc = results.groupby(["Wave", "Noise"])["AUC"].mean().unstack().loc[WAVE_NAMES]
    print(f"\n{name}\n{auc.round(2).to_string()}")

    ax.pcolormesh(auc.to_numpy(), cmap=blues, vmin=0.5, vmax=1.0, edgecolors="white", linewidth=2)
    for (row, col), value in np.ndenumerate(auc.to_numpy()):
        ax.text(col + 0.5, row + 0.5, f"{value:.2f}", ha="center", va="center", fontsize=10,
                color="white" if value > 0.8 else INK)
    ax.set(title=name, xlabel="Noise level")
    ax.set_xticks(np.arange(len(NOISE_LEVELS)) + 0.5, [f"{level:g}" for level in NOISE_LEVELS])
    ax.set_yticks(np.arange(len(WAVE_NAMES)) + 0.5, WAVE_NAMES)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
axes[0].invert_yaxis()
fig.savefig(FIGURES / "detection.png", dpi=200)
