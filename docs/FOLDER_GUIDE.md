# Folder Guide — Probing Shortcut Learning in CLIP

A walkthrough of what every file and folder does, and how the pieces connect.
This matches the architecture laid out in `file (1).md` (the master brief).

Current status: the **top-priority slice is complete** — the typographic /
lexical-override experiment (H1a), the attention heatmap, and the Gradio demo
all run locally on CPU with a tiny synthetic dataset (no GPU, no downloads
beyond the CLIP model itself).

---

## Top-level map

```
CLIP project/
├── run_experiment.py     ← RUN THIS to reproduce the H1a result + plots
├── app.py                ← RUN THIS to launch the interactive demo
├── requirements.txt      ← dependencies (CPU torch is fine)
├── .gitignore            ← keeps caches/large artifacts out of git
├── FOLDER_GUIDE.md       ← this file
│
├── src/                  ← all reusable logic (imported by the two scripts above)
├── results/              ← generated plots + tables (created on run)
├── data_cache/           ← HuggingFace / dataset cache (auto-created)
├── third_party/          ← drop real cloned datasets here later (auto-created)
│
├── file (1).md           ← master brief: the full 4-experiment vision
├── file.md               ← brief for the Colab-cell delivery format
└── file (2).md           ← note about running CPU/here instead of GPU
```

---

## The two things you run

### `run_experiment.py` — reproduce the experiment
Loads CLIP, runs the full H1a sweep on the built-in synthetic images, prints a
results table (flip rate, confidence shift, bootstrap CI, McNemar p-value),
and saves plots + CSV/JSON into `results/`.
Run it: `python run_experiment.py`

### `app.py` — the interactive demo
A Gradio app: upload an image (or pick a preset), type a false label, adjust
size/contrast/position, and watch CLIP's top-3 predictions flip live. Toggle
the attention heatmap to see CLIP's focus jump to the injected text.
Run it: `python app.py` (opens a local URL; `share=True` also gives a public
link for a classroom QR code).

---

## `src/` — the reusable package

Everything here is imported by `run_experiment.py` and `app.py`. Split so each
file has one job, matching the module layout in `file (1).md`.

| File | What it does |
|------|--------------|
| `config.py` | Central settings: paths, random seed (42), the CLIP variants, and an `ExperimentConfig` with all tunable knobs (batch size, sample caps, hypothesis-tagging thresholds). Change experiment behavior here. |
| `utils.py` | Reproducibility + plumbing: `set_seed()` (seeds python/numpy/torch), `get_device()` (auto CPU/GPU), logging, `ensure_dir()`. |
| `models.py` | `CLIPWrapper` — the single interface every experiment uses to talk to CLIP: `score(image, captions)`, `predict(image, labels)`, `embed_image/embed_text`. Loads with eager attention so the heatmap can read attention weights. `load_clip()` caches the model so it loads once. |
| `stats.py` | The statistics layer: `bootstrap_ci`, `mcnemar_test`, `binomial_test`, `wilcoxon_gt_zero`, and `tag()` which auto-labels each result "supports H1x" or "fails to reject H0" against the thresholds. This is what lets us state the falsification condition cleanly. |
| `attention.py` | `attention_heatmap()` — attention rollout over CLIP's vision transformer, returning a [0,1] heatmap aligned to the image. The evidence that the failure is a *reading* mechanism, not random noise. |
| `viz.py` | Plot helpers (matplotlib, headless-safe): `flip_rate_bar` (flip rate vs. size/contrast with the noise-control reference line), `counting_curve` (for later), `overlay_heatmap` (heatmap on image). |

### `src/data/` — data loaders
Every loader returns the same shape so experiments don't care about the source:
a `Sample(image, correct_caption, [distractor_captions], metadata)`.

| File | What it does |
|------|--------------|
| `base.py` | Defines the canonical `Sample` schema + a `take()` helper to cap sample counts for fast runs. |
| `base_photos.py` | Supplies the "clean" images for H1a. Uses any real photos you drop in `data_cache/base_photos/<label>/`, otherwise falls back to 5 built-in synthetic renders (apple, banana, cup, car, cat) so it works offline. Also defines the candidate `label_space()`. |
| `synthetic.py` | The image generators (PIL): `overlay_text_label()` makes the false-label image **and** a matched visual-noise control (same disruption, no readable text — this is what rules out the "just OOD" null). `make_counting_scene()` / `counting_samples()` generate shape scenes for the future counting experiment. |

### `src/experiments/` — one module per hypothesis
| File | What it does |
|------|--------------|
| `typographic.py` | **H1a — lexical override.** Sweeps size × contrast × position over the base images, scores clean vs. manipulated vs. noise-control with CLIP, and returns flip rate, confidence shift, a bootstrap CI, a McNemar test, and a tagged verdict. |

---

## How a run flows (H1a)

```
run_experiment.py
  └─ set_seed() ................... utils.py
  └─ load_clip("vit-b-32") ........ models.py        (loads CLIP once)
  └─ typographic.run(clip) ........ experiments/typographic.py
        ├─ load_base_photos() ...... data/base_photos.py   (clean images)
        ├─ overlay_text_label() .... data/synthetic.py      (manip + noise control)
        ├─ clip.predict() .......... models.py              (top-1 per condition)
        ├─ bootstrap_ci / mcnemar .. stats.py               (significance)
        └─ tag() ................... stats.py               ("supports H1a")
  └─ viz.flip_rate_bar() .......... viz.py            (saves PNGs)
  └─ writes CSV + JSON ............ results/
```

---

## `results/` — what gets produced
- `typographic_trials.csv` — one row per image/condition (raw data).
- `typographic_summary.json` — headline metrics + the tagged hypothesis verdict.
- `flip_rate_by_size.png`, `flip_rate_by_contrast.png` — the flip-rate charts
  with the noise-control reference line.
- `heatmap_demo.png` — example attention overlay (text patch lit up).

---

## Where this sits in the `file (1).md` plan

Done (top priority #1 and #2 from the brief):
- ✅ Typographic attack experiment (H1a) + live Gradio flip
- ✅ Attention heatmap overlay

Not built yet (lower priority — the folders/skeleton are ready for them):
- ⬜ Binding (H1b) and word-order (H1c) experiments → add `src/experiments/binding.py`,
  `word_order.py` and their ARO data loader back into `src/data/`.
- ⬜ Counting (H1d) → add `src/experiments/counting.py` (the scene generator in
  `synthetic.py` is already there).
- ⬜ `generalization.py` across CLIP variants, and `main.ipynb` for Colab.

The `src/` package structure is intentionally kept so each remaining experiment
drops into `src/experiments/` and reuses `models.py`, `stats.py`, and `viz.py`
without rework.
