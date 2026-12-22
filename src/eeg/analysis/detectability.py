"""
How Large Must a Burst Be to Be Found?

"Noise level 10" means something different for every kind of noise. This
module asks a question with a physical unit instead: how many microvolts must
a burst reach for the detector to score 0.90? That score (AUC) is the chance
that a stretch with a burst looks more like one than a stretch without.

The detector is template matching: multiply the signal by the known burst and
add up. Its score has a spread that depends only on how much noise power sits
at the burst's own frequencies, so the answer can be predicted from the noise
spectrum, without running a detection experiment.

Functions
---------
make_burst     : The thesis's burst shape, one unit tall.
measured_size  : Burst size needed, found by trying the detector on the noise.
predicted_size : Burst size needed, worked out from the noise spectrum.
thesis_auc     : The thesis's own score, for any set of noise segments.
"""

import numpy as np
from scipy.signal import oaconvolve, welch
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

DURATION = 3.333


def make_burst(frequency, sampling_rate):
    """Return a sine wave under a Gaussian envelope, one unit tall, zero mean."""
    n = int(DURATION * sampling_rate)
    burst = np.sin(2 * np.pi * frequency * np.arange(n) / sampling_rate)
    burst *= np.exp(-np.linspace(-1, 1, n) ** 2)
    return burst - burst.mean()


def measured_size(noise, burst, auc=0.9, n_pairs=5000, seed=0):
    """Burst size at which template matching reaches ``auc`` in this noise.

    The burst adds ``size * sum(burst**2)`` to the score, so the size needed is
    read straight from how much the scores of two noise stretches differ. No
    shape is assumed for the noise.

    Parameters
    ----------
    noise : np.ndarray
        Channels by samples.
    burst : np.ndarray
        Output of ``make_burst``.

    Returns
    -------
    size : np.ndarray
        One value per channel, in the units of ``noise``.
    """
    scores = oaconvolve(noise, burst[None, ::-1], mode="valid", axes=1)
    first, second = np.random.default_rng(seed).integers(scores.shape[1], size=(2, n_pairs))
    gaps = np.abs(scores[:, first] - scores[:, second])
    return np.quantile(gaps, 2 * auc - 1, axis=1) / np.sum(burst**2)


def predicted_size(noise, burst, sampling_rate, auc=0.9):
    """The same burst size, predicted from the power spectrum of the noise.

    The variance of the detector's score is the noise spectrum weighted by the
    burst's spectrum. For bell-shaped scores that fixes the AUC.

    Parameters and return value are as in ``measured_size``.
    """
    n = 1024
    freqs, power = welch(noise, sampling_rate, nperseg=n, axis=1)
    weight = np.abs(np.fft.rfft(burst, n)) ** 2
    spread = np.sqrt(power @ weight * freqs[1])
    return np.sqrt(2) * norm.ppf(auc) * spread / np.sum(burst**2)


def thesis_auc(segments, burst, level, seed=0):
    """AUC of the detector in ``roc_real_eeg``, using ``segments`` as noise.

    Every noise segment is scaled to unit variance and multiplied by ``level``.
    A random half receives the burst; the other half stays noise only.

    Parameters
    ----------
    segments : np.ndarray
        Trials by samples, each as long as ``burst``.
    burst : np.ndarray
        Burst at the amplitude to test.
    level : float
        Noise level, as in the thesis.
    """
    def standardise(x):
        return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True)

    trials = level * standardise(segments)
    present = np.random.default_rng(seed).permutation(len(trials)) < len(trials) // 2
    trials[present] += burst
    return roc_auc_score(present, standardise(trials) @ standardise(burst))
