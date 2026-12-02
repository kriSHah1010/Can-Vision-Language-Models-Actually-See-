# Probing Shortcut Learning in CLIP

**A DSCI-D515 project investigating whether CLIP relies on textual shortcuts instead of compositional visual understanding.**

This project evaluates CLIP ViT-B/32 with three controlled experiments. It runs on CPU and generates its experiment images locally; no dataset download is required.

## Dashboard preview

![Preview of the project results dashboard](docs/image/dashboard-preview.png)

To add the screenshot, save it as `docs/image/dashboard-preview.png` in the project root. The dashboard itself is generated at `results/dashboard.html` after following the steps below.

## Findings

| Hypothesis | Experiment | Result |
|---|---|---|
| **H1a · Lexical override** | Add a false word to an image and compare it with a matched noise control. | The false word flipped predictions in about **93%** of trials, versus **7%** for noise. |
| **H1b · Attribute binding** | Compare a correct caption with one that swaps object colors. | Pairwise accuracy was about **43%**, near chance. |
| **H1c · Word order** | Compare captions with reversed subject/role order. | Similarity changed very little (Wilcoxon *p* = 0.95). |

These results are consistent with CLIP being sensitive to lexical cues and less reliable at some compositional distinctions.

## Quick start

### 1. Set up the environment

Use Python 3.11 or newer (the project was tested with Python 3.13). From the project root, create a virtual environment and install the pinned dependencies:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first run downloads the CLIP model (about 600 MB), so an internet connection is needed once.

### 2. Run the experiments

```bash
python run_experiment.py
```

This runs H1a, H1b, and H1c and saves their tables and plots to `results/`. To run only one experiment:

```bash
python run_experiment.py h1a
```

Replace `h1a` with `h1b` or `h1c` to select another experiment.

### 3. Build and view the report

After running the experiments, build the dashboard:

```bash
python build_report.py
```

Open `results/dashboard.html` in a browser. The generated `results/` directory is ignored by Git; run the commands above to recreate it.

### 4. Launch the interactive demo (optional)

```bash
python app.py
```

Open `http://127.0.0.1:7860` in your browser. Press **Ctrl+C** in the terminal to stop the app.

## Add a dashboard screenshot

1. Open `results/dashboard.html` in your browser.
2. Take a screenshot of the part of the dashboard you want to show.
3. Create `docs/image/` if it does not exist.
4. Save the image as `dashboard-preview.png` inside that folder.

The README image above will then display it automatically.

## Optional: use your own photos in the demo

Add photos under `data_cache/base_photos/<label>/`, for example `data_cache/base_photos/apple/apple1.jpg`, then restart the app. The photos will appear as Before/After presets.

## Project structure

```text
app.py              Gradio demo
run_experiment.py   Runs the experiments and saves results
build_report.py     Builds the HTML dashboard and heatmap
requirements.txt    Pinned Python dependencies
src/                Models, data generators, experiments, statistics, and plots
docs/               Project documentation and dashboard screenshot
```

`results/`, `data_cache/`, and `third_party/` are generated or local-data folders and are excluded from Git by default.
