# When does a brain rhythm disappear into the noise?

*Honors thesis in computational neuroscience, Brown University, 2025.*

An electrode on the scalp hears the brain's rhythms through a wall of noise. An
algorithm that says "that was alpha" might be right, or might be reading patterns
into static. With a real recording you can rarely tell, because nobody knows what
the brain was truly doing.

So this thesis builds signals where the answer is known, buries them in noise, and
measures the moment each rhythm is lost.

![Five simulated bursts, then the same signal buried in white noise](figures/signal.png)

Delta is still visible in the bottom trace. Gamma, between 7 and 10 seconds, is
gone. Or is it only hidden from the eye?

## The answer depends on the noise

![Detection score by band, noise level and noise type](figures/detection.png)

Each number is a detection score (AUC). **1.00** means the detector always finds
the rhythm. **0.50** means it is guessing.

- **White noise hides gamma first.** It is spread evenly over all frequencies, so
  the faint, fast rhythms drown first. At level 1, gamma scores 0.58 and delta 0.97.
- **Pink noise hides delta first.** Its power sits at low frequencies, as it does in
  real EEG. The order flips: delta falls to 0.66 while theta holds at 0.92.
- **Sine-based noise leaves gaps.** Its nine tones stop at 30 Hz, so gamma, at 40,
  sits in a quiet spot. Theta and alpha survive in the gaps between tones.

It is not only how much noise there is. It is *where* the noise sits.

## Then, with real brains

The noise above comes from formulas. A follow-up to the thesis swaps it for recorded
EEG: [109 people](https://doi.org/10.13026/C28G6P) at rest, first with eyes open, then
closed. It also swaps "noise level" for a unit that means the same everywhere. How many
microvolts must a burst reach to score 0.90?

![Burst size needed in each band, and predicted against measured sizes](figures/recorded.png)

- **Slow rhythms need the biggest bursts.** Delta needs 14 microvolts and gamma 1.6,
  because most of the power in real EEG sits at low frequencies.
- **Closing your eyes hides alpha.** The resting brain makes alpha of its own, so a
  burst has to be about half as large again to stand out. This held for 94% of people.
- **You can know in advance.** The noise spectrum from one half of a recording predicts
  the size needed in the other half, with a typical error of 13%.

**Does the thesis hold up?** Its most striking result does: in EEG-like noise, gamma is
the easiest band to find. In recorded EEG its lead is smaller. Scores at noise level 10:

| Noise | Delta | Theta | Alpha | Beta | Gamma |
|---|---|---|---|---|---|
| Sine-based | 0.58 | 0.84 | 0.93 | 0.61 | **0.97** |
| Recorded EEG | 0.61 | 0.68 | 0.67 | 0.70 | **0.76** |

Recorded noise has no gaps to hide in, so theta and alpha lose their advantage.

## How it works

1. **Write a sentence in rhythms.** A random sequence picks one of the five bands
   for each 3.3-second slot.
2. **Turn it into a signal.** Every slot becomes a burst at that band's frequency,
   swelling and fading like the short-lived rhythms seen in real recordings.
3. **Bury it.** Add noise: white, pink, sine-based or recorded.
4. **Look for each band.** A short-time Fourier transform measures the power in each
   band over time.
5. **Mark the answers.** The true sequence is known, so every detection can be
   checked.

| Band | Range | Test frequency | Often linked to |
|---|---|---|---|
| Delta | 0.5–4 Hz | 2 Hz | Deep sleep |
| Theta | 4–8 Hz | 6 Hz | Drowsiness, memory |
| Alpha | 8–12 Hz | 10 Hz | Relaxed, eyes closed |
| Beta | 12–30 Hz | 20 Hz | Focus, movement |
| Gamma | 30–100 Hz | 40 Hz | Attention, perception |

## What to keep in mind

- **The bursts are always simulated.** That is how the right answer is known, even when
  the noise is recorded.
- **Sine-based noise imitates EEG.** It is nine sine waves from 0.5 to 30 Hz plus a
  little white noise. It contains no recording, even where a file name says `real_eeg`.
  Only `run_recorded_eeg` uses recordings.
- **The detector matters too.** The first chart measures band power. The section on
  recorded EEG uses a second detector that knows the exact shape it is looking for. For
  gamma in sine-based noise at level 10, that lifts the score from 0.55 to 0.97.
- **So the microvolts are a best case.** A detector that has to guess the shape or the
  timing needs a larger burst. Real gamma is also faint, and muscle activity overlaps it.

## Run it

```bash
git clone https://github.com/peterajhgraham/honors-thesis.git
cd honors-thesis
pip install -r requirements.txt
python -m experiments.run_summary
```

That redraws the first two figures and prints the scores, in under a minute. The other
experiments go deeper:

| Command | What you get |
|---|---|
| `python -m experiments.run_recorded_eeg` | The recorded-EEG results and figure. Downloads 270 MB once; add `10` to try ten people |
| `python -m experiments.run_roc_white_noise` | Full ROC and precision curves in white noise, up to level 500 |
| `python -m experiments.run_roc_pink_noise` | The same in pink noise |
| `python -m experiments.run_roc_real_eeg_noise` | The second detector in sine-based noise |
| `python -m experiments.run_eeg_synthetic` | One signal taken apart into its bands and rebuilt |
| `python -m experiments.run_bigram` | A check that the sequence generator follows its own statistics |
| `python -m experiments.run_gradient_descent` | Gradient descent from scratch, with a 3D loss surface |

Most of these open their charts in windows. Without a display, put `MPLBACKEND=Agg` in
front. To run the tests: `python -m unittest discover tests`.

## Find your way around

| Path | What it holds |
|---|---|
| [`honors_thesis_comp_neuro.pdf`](honors_thesis_comp_neuro.pdf) | The thesis |
| [`RESEARCH_CONTEXT.md`](RESEARCH_CONTEXT.md) | EEG explained for people who know machine learning |
| `src/eeg/synthetic/` | Making the signals |
| `src/eeg/analysis/` | Noise, detectors, scoring and plots |
| `src/eeg/recordings.py` | Fetching and cleaning the recorded EEG |
| `src/eeg/decomposition/` | Splitting a signal into bands |
| `src/sequences/` | Sequence generators |
| `experiments/` | One script per experiment |
| `code.py` | The original single script, kept for the record (the only part that needs PyTorch) |

## Data and further reading

The recordings are the *EEG Motor Movement/Imagery Dataset* from PhysioNet, shared under
the Open Data Commons Attribution License. They are downloaded when needed, not stored here.

- Schalk et al. (2004). *BCI2000: a general-purpose brain-computer interface (BCI)
  system.* IEEE Transactions on Biomedical Engineering.
- Goldberger et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation.
- Tallon-Baudry & Bertrand (1999). *Oscillatory gamma activity in humans and its
  role in object representation.* Trends in Cognitive Sciences.
- Lotte et al. (2018). *A review of classification algorithms for EEG-based
  brain–computer interfaces: a 10 year update.* Journal of Neural Engineering.

## Cite

```bibtex
@thesis{graham2025testbed,
  author = {Graham, Peter Alexander},
  title  = {Using Artificial Intelligence to Better Understand Natural Intelligence:
            Developing a Synthetic EEG Testbed for Evaluating Brain State Detection Algorithms},
  school = {Brown University},
  year   = {2025},
  type   = {Senior Honors Thesis}
}
```

MIT License.
