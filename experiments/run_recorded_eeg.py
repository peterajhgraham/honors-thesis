"""
Experiment: Recorded EEG as the Noise

A follow-up to the thesis. The noise is resting EEG from 109 people instead
of a formula. Three questions:

1. How large must a burst be, in microvolts, to score 0.90?
2. Can that be predicted from the noise spectrum alone? The prediction uses
   the first half of each recording and is tested on the second half.
3. What does the thesis's own score look like in recorded noise?

The first run downloads about 270 MB into ``data/``. For a quick look, use
fewer people: ``python -m experiments.run_recorded_eeg 10``. Only the full run
redraws the README figure.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eeg.analysis.detectability import make_burst, measured_size, predicted_size, thesis_auc
from src.eeg.analysis.noise import MAX_SHIFT, SAMPLING_RATE as THESIS_RATE, generate_clean_eeg_noise
from src.eeg.analysis.roc_real_eeg import AMPLITUDES, FREQUENCIES, WAVE_NAMES
from src.eeg.recordings import N_PEOPLE, SAMPLING_RATE, load_recording

LEVELS = [1, 2, 5, 10, 20]
SEGMENTS_PER_PERSON = 20
BURSTS = [make_burst(f, SAMPLING_RATE) for f in FREQUENCIES]
INK, MUTED, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2370cd", "#f47230"


def analyse(job):
    """Burst sizes for one recording (middle electrode), plus random segments of it."""
    person, eyes = job
    eeg = load_recording(person, eyes)
    first, second = np.array_split(eeg, 2, axis=1)
    sizes = pd.DataFrame({
        "Person": person, "Eyes": eyes, "Wave": WAVE_NAMES,
        "Needed": [np.median(measured_size(eeg, b)) for b in BURSTS],
        "Predicted": [np.median(predicted_size(first, b, SAMPLING_RATE)) for b in BURSTS],
        "Measured": [np.median(measured_size(second, b)) for b in BURSTS],
    })
    rng = np.random.default_rng(person)
    n = len(BURSTS[0])
    starts = rng.integers(eeg.shape[1] - n, size=SEGMENTS_PER_PERSON)
    electrodes = rng.integers(len(eeg), size=SEGMENTS_PER_PERSON)
    return sizes, np.stack([eeg[e, s : s + n] for e, s in zip(electrodes, starts)])


def score_table(segments, sampling_rate):
    """The thesis's AUC for every band and noise level."""
    return pd.DataFrame(
        [[thesis_auc(segments, a * make_burst(f, sampling_rate), level) for level in LEVELS]
         for f, a in zip(FREQUENCIES, AMPLITUDES)],
        index=WAVE_NAMES, columns=LEVELS,
    ).round(2)


def draw(sizes, path):
    """Left: burst size needed per band. Right: prediction against measurement."""
    plt.rcParams.update({"text.color": INK, "axes.titlesize": 12, "axes.titlelocation": "left"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1.45, 1], layout="constrained")

    for eyes, color, offset in [("open", BLUE, -0.16), ("closed", ORANGE, 0.16)]:
        needed = sizes[sizes.Eyes == eyes].groupby("Wave").Needed
        low, middle, high = (needed.quantile(q).loc[WAVE_NAMES] for q in (0.25, 0.5, 0.75))
        rows = np.arange(len(WAVE_NAMES)) + offset
        left.hlines(rows, low, high, color=color, linewidth=2)
        left.plot(middle, rows, "o", color=color, markersize=9, label=f"Eyes {eyes}")
        for row, value, end in zip(rows, middle, high):
            left.text(end * 1.06, row, f"{value:.1f}", va="center", color=MUTED, fontsize=10)
    left.set(title="Burst size needed to score 0.90", xscale="log", xlim=(0.9, 27),
             xlabel="Microvolts (dot: middle person, line: middle half of people)")
    left.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    left.set_yticks(range(len(WAVE_NAMES)), [f"{w}, {f} Hz" for w, f in zip(WAVE_NAMES, FREQUENCIES)])
    left.invert_yaxis()
    left.legend(frameon=False, loc="lower right")

    limits = (0.4, 80)
    right.plot(limits, limits, color=MUTED, linewidth=1)
    right.plot(sizes.Predicted, sizes.Measured, "o", color=BLUE, alpha=0.3, markersize=4, markeredgewidth=0)
    right.set(title="Predicted from one half, tested on the other", xscale="log", yscale="log",
              xlim=limits, ylim=limits, aspect="equal", xlabel="Predicted microvolts", ylabel="Measured microvolts")
    right.text(0.55, 40, "On the line = perfect", color=MUTED, fontsize=10)
    for axis in (right.xaxis, right.yaxis):
        axis.set_major_formatter("{x:g}")

    for ax in (left, right):
        ax.minorticks_off()
        ax.tick_params(length=0, colors=MUTED)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.grid(axis="x" if ax is left else "both", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    people = range(1, min(int(sys.argv[1]) if len(sys.argv) > 1 else N_PEOPLE, N_PEOPLE) + 1)
    jobs = [(person, eyes) for eyes in ("open", "closed") for person in people]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(analyse, jobs))
    sizes = pd.concat([r[0] for r in results], ignore_index=True)

    needed = sizes.pivot_table(index="Wave", columns="Eyes", values="Needed", aggfunc="median", sort=False)
    print(f"\nMicrovolts needed to score 0.90, middle of {len(people)} people")
    print(needed.round(1).to_string())

    alpha = sizes[sizes.Wave == "Alpha"].pivot(index="Person", columns="Eyes", values="Needed")
    print(f"\nAlpha needs a larger burst with eyes closed in {(alpha.closed > alpha.open).mean():.0%} of people")

    error = (sizes.Predicted / sizes.Measured - 1).abs().median()
    print(f"Prediction from the other half of the recording: typical error {error:.0%}")

    shifts = np.linspace(0, MAX_SHIFT, len(people) * SEGMENTS_PER_PERSON, dtype=int)
    sines = np.stack([generate_clean_eeg_noise(len(make_burst(1, THESIS_RATE)), s) for s in shifts])
    recorded = np.concatenate([r[1] for r, (_, eyes) in zip(results, jobs) if eyes == "open"])
    print(f"\nThesis score (AUC) by noise level, sine-based noise\n{score_table(sines, THESIS_RATE).to_string()}")
    print(f"\nThesis score (AUC) by noise level, recorded EEG, eyes open\n{score_table(recorded, SAMPLING_RATE).to_string()}")

    if len(people) == N_PEOPLE:
        draw(sizes, "figures/recorded.png")
