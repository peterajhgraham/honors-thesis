"""
Recorded EEG

Downloads resting-state EEG from the public EEG Motor Movement/Imagery
Dataset (Schalk et al., 2004; PhysioNet, https://doi.org/10.13026/C28G6P):
109 people, 64 electrodes, 160 samples per second, about one minute each
with eyes open and eyes closed. The files stay in ``data/``, outside git.

Functions
---------
load_recording : One person's resting recording, in microvolts.
"""

import urllib.request
from pathlib import Path

import numpy as np
import pyedflib
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

URL = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0"
DATA = Path("data/eegmmidb")
RUNS = {"open": 1, "closed": 2}
N_PEOPLE = 109
SAMPLING_RATE = 160


def load_recording(person, eyes="open"):
    """Return one resting recording, downloading it on first use.

    Slow drift (below 0.5 Hz) and 60 Hz mains hum are filtered out, and the
    first and last second are dropped because filters distort the edges.

    Parameters
    ----------
    person : int
        1 to 109.
    eyes : str
        ``"open"`` or ``"closed"``.

    Returns
    -------
    eeg : np.ndarray
        Electrodes by samples, in microvolts.
    """
    name = f"S{person:03d}R{RUNS[eyes]:02d}.edf"
    path = DATA / name
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{URL}/S{person:03d}/{name}", timeout=60) as response:
            content = response.read()
        partial = path.with_suffix(".part")
        partial.write_bytes(content)
        partial.replace(path)

    with pyedflib.EdfReader(str(path)) as edf:
        if edf.getSampleFrequency(0) != SAMPLING_RATE:
            raise ValueError(f"{name}: expected {SAMPLING_RATE} samples per second")
        eeg = np.stack([edf.readSignal(i) for i in range(64)])

    drift = butter(4, 0.5, "high", fs=SAMPLING_RATE, output="sos")
    hum = tf2sos(*iirnotch(60, 30, fs=SAMPLING_RATE))
    eeg = sosfiltfilt(hum, sosfiltfilt(drift, eeg, axis=1), axis=1)
    return eeg[:, SAMPLING_RATE:-SAMPLING_RATE]
