# Probing Shortcut Learning in CLIP

**Course:** DSCI-D515 · Statistical Learning
**Question:** Does CLIP's zero-shot accuracy come from genuine visual understanding,
or from *shortcuts* — reading text in the image and matching words as an unordered bag?

---

## 1. Hypothesis

**H1 — CLIP relies on shortcuts, not compositional visual understanding.** We test
three sub-hypotheses, each as a controlled comparison (never a raw accuracy number
alone):

| | Sub-hypothesis | Shortcut being tested |
|---|---|---|
| **H1a** | Lexical override | CLIP's prediction flips toward a false word printed on the image |
| **H1b** | Binding blindness | CLIP can't tell a correct attribute-object binding from a swapped one |
| **H1c** | Order insensitivity | Reversing caption roles barely changes CLIP's similarity |

**Null (H0):** failures are ordinary out-of-distribution effects, not shortcuts.
We rule this out by keeping every manipulation visually in-distribution and using
**minimal pairs** that differ in exactly one controlled factor.

**Falsification:** H1 would be falsified if (a) a false label moves predictions no
more than a matched visual-noise control, **and** (b) swapped-binding / reversed-order
accuracy is statistically indistinguishable from correct-pair accuracy.

---

## 2. Method

- **Model:** `openai/clip-vit-base-patch32` (HuggingFace `transformers`), run on CPU.
- **Seed:** 42 everywhere (data generation, sampling) for reproducibility.
- **Data:** small, controlled, synthetic minimal pairs generated with PIL — no
  external downloads, so the whole study reproduces anywhere in ~1 minute.
  - H1a: clean object images + a legible false-text overlay, swept over
    size × contrast, **plus a matched visual-noise control** (same-size random
    patch, no readable text).
  - H1b: two colored shapes; the negative caption swaps the two colors
    (same words, different binding).
  - H1c: two shapes laid out left-to-right; the negative reverses the roles
    (same words, reversed order).
- **Statistics (`src/stats.py`):** bootstrap 95% CIs, McNemar's test (paired binary),
  exact binomial test vs. chance, one-sided Wilcoxon signed-rank. Each result is
  auto-tagged "supports H1x" or "fails to reject H0".

---

## 3. Results

| Hypothesis | Metric | Result | Control / chance | Test | Verdict |
|---|---|---|---|---|---|
| **H1a** | flip rate → false word | **0.93** (95% CI 0.83–1.00) | noise control **0.07** | McNemar p = **3.1e-5** | **supports H1a** |
| **H1b** | pairwise binding accuracy | **0.43** (95% CI 0.32–0.57) | chance **0.50** | binomial p = **0.37** | **supports H1b** (near-chance) |
| **H1c** | order-sensitivity score | **−0.0009** (95% CI −0.003–0.001) | no sensitivity **0** | Wilcoxon p = **0.95** | **supports H1c** (order-blind) |

*(n = 30 trials for H1a; 60 minimal pairs each for H1b and H1c.)*

**Reading the results, control-vs-manipulation style:**

- **H1a.** Injecting a legible false label flips CLIP's top prediction to that word
  **93%** of the time. The matched noise patch — same visual disruption, no readable
  text — flips it only **7%**. The gap is the whole point: the disruption only works
  when it is *readable text*, so this is not generic OOD degradation. H0 is ruled out.
- **H1b.** CLIP picks the correctly-bound caption over its color-swapped twin only
  **43%** of the time — statistically indistinguishable from a coin flip (p = 0.37),
  with a mean similarity margin of essentially zero. Same words, different meaning,
  and CLIP can't tell them apart.
- **H1c.** Reversing "A is to the left of B" into "B is to the left of A" moves CLIP's
  similarity by **≈ 0** (median 0.000, Wilcoxon p = 0.95; pairwise accuracy exactly
  0.50). Word order carries no signal for the model here.

---

## 4. Visuals

| File | What it shows |
|---|---|
| `results/dashboard.png` | **Main slide** — all three experiments side by side, each framed against its control/chance line. |
| `results/hero_heatmap.png` | Attention rollout on a typographic-attack image: CLIP's attention sits on the injected word, not the object. The "mechanism, not just failure" evidence. |
| `results/flip_rate_by_size.png` | H1a flip rate rising with label size, vs. the noise-control line. |
| `results/flip_rate_by_contrast.png` | H1a flip rate rising with label contrast. |

---

## 5. Course framing

- **Control vs. manipulation.** Every claim is a *difference* between a control and a
  manipulated condition (flip rate vs. noise control; accuracy vs. chance; sensitivity
  vs. zero), never a bare low number.
- **Bias–variance / model assessment.** CLIP's contrastive pretraining biases it toward
  cheap, high-coverage cues (text, word co-occurrence) that minimize loss on web data.
  Those cues generalize well on average but fail systematically on composition — a bias
  problem, not a variance one, which is why bigger samples won't fix it.
- **Generalization & overfitting.** The shortcuts are a form of overfitting to the
  pretraining distribution's correlations. The minimal-pair design isolates exactly where
  that generalization breaks.

**On null results.** If any experiment had *failed* to show its effect, that is a
reportable outcome, not a dead end — it would mean CLIP was more robust than predicted
on that axis, and we'd document the manipulation and analyze why. In this run all three
effects appeared.

---

## 6. Reproduce

```bash
pip install -r requirements.txt
python run_experiment.py      # runs H1a, H1b, H1c; writes tables + plots
python build_report.py        # builds dashboard.png + hero_heatmap.png
python app.py                 # launches the interactive "fool CLIP" demo
```

**Scope note.** This presentation slice covers the top-priority experiments (H1a–H1c)
plus the interactive demo. The counting experiment (H1d) and cross-variant
generalization are scoped out for the class demo and can be added later; the project
structure (see `FOLDER_GUIDE.md`) leaves room for them.
