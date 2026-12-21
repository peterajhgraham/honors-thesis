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

## How it works

1. **Write a sentence in rhythms.** A random sequence picks one of the five bands
   for each 3.3-second slot.
2. **Turn it into a signal.** Every slot becomes a burst at that band's frequency,
   swelling and fading like the short-lived rhythms seen in real recordings.
3. **Bury it.** Add one of three kinds of noise, at levels from 0.1 to 500.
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

- **Everything here is simulated.** The sine-based noise imitates EEG: nine sine
  waves from 0.5 to 30 Hz plus a little white noise. It contains no recording, even
  where a file name says `real_eeg`.
- **Real gamma would have it harder.** Real noise does not stop at 30 Hz.
- **The detector matters too.** `run_roc_real_eeg_noise` uses a second detector that
  knows the exact shape it is looking for. In sine-based noise it still scores 0.97
  for gamma at level 10, where band power alone scores 0.55.

## Run it

```bash
git clone https://github.com/peterajhgraham/honors-thesis.git
cd honors-thesis
pip install -r requirements.txt
python -m experiments.run_summary
```

That redraws both figures above and prints the scores, in under a minute. The other
experiments go deeper:

| Command | What you get |
|---|---|
| `python -m experiments.run_roc_white_noise` | Full ROC and precision curves in white noise, up to level 500 |
| `python -m experiments.run_roc_pink_noise` | The same in pink noise |
| `python -m experiments.run_roc_real_eeg_noise` | The second detector in sine-based noise |
| `python -m experiments.run_eeg_synthetic` | One signal taken apart into its bands and rebuilt |
| `python -m experiments.run_bigram` | A check that the sequence generator follows its own statistics |
| `python -m experiments.run_gradient_descent` | Gradient descent from scratch, with a 3D loss surface |

These open their charts in windows. Without a display, put `MPLBACKEND=Agg` in front.

## Find your way around

| Path | What it holds |
|---|---|
| [`honors_thesis_comp_neuro.pdf`](honors_thesis_comp_neuro.pdf) | The thesis |
| [`RESEARCH_CONTEXT.md`](RESEARCH_CONTEXT.md) | EEG explained for people who know machine learning |
| `src/eeg/synthetic/` | Making the signals |
| `src/eeg/analysis/` | Noise, detectors, scoring and plots |
| `src/eeg/decomposition/` | Splitting a signal into bands |
| `src/sequences/` | Sequence generators |
| `experiments/` | One script per experiment |
| `code.py` | The original single script, kept for the record (the only part that needs PyTorch) |

## Further reading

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
