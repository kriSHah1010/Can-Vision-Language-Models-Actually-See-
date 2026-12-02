# Testing Shortcut Use in CLIP: Controlled Probes of Text, Attribute Binding, and Word Order

**Course project paper**  
**DSCI-D515 · Statistical Learning**

## Abstract

Contrastive vision–language models can perform zero-shot image classification by comparing images with natural-language descriptions. High average accuracy, however, does not establish that a model binds attributes to the right objects or uses spatial language compositionally. This project probes three possible shortcuts in OpenAI CLIP ViT-B/32: lexical attraction to a false word printed on an image (H1a), weak color–object binding (H1b), and sensitivity to reversed left–right language (H1c). We ran the model on CPU with a fixed seed and locally generated images. Across 30 image-condition trials built from five synthetic object renders, a false text label became the top prediction in 28 cases (93.3%), compared with 2 cases (6.7%) for a random-texture control. The reported exact McNemar test comparing clean and manipulated classification correctness was p = 3.05 × 10⁻⁵. In 60 color-binding pairs, the correct caption won 26 times (43.3%; two-sided exact binomial p = .366). In 60 spatial-order pairs, the correct caption won 30 times, with mean cosine-similarity difference −0.00092 (95% bootstrap interval [−0.00273, 0.00091]; one-sided Wilcoxon p = .954). These small, synthetic probes are consistent with shortcut sensitivity, but they do not establish population-level model behavior: repeated conditions share only five base images, the pair datasets are generated templates rather than benchmark samples, and nonsignificance is not evidence of equivalence. The project also provides an attention-rollout visualization and a local interactive demonstration.

**Keywords:** CLIP; vision–language models; compositionality; shortcut learning; minimal pairs; model assessment

## 1. Introduction

Models trained on image–text pairs can classify images using candidate captions that were not part of a fixed training label set. This flexibility is one reason contrastive vision–language pretraining has attracted attention: the model learns a shared representation in which related image and text embeddings have high similarity (Radford et al., 2021). A successful prediction may nevertheless rely on correlations that are easier than the intended visual task. Reading a word printed on an object, matching the same set of words in two captions, or overlooking which object is left of another can all produce plausible scores without robust compositional understanding.

This project asks a bounded question: under small, controlled interventions, does CLIP ViT-B/32 respond to lexical cues and lose sensitivity to attribute binding or word order? It is a course-scale probe, not a comprehensive benchmark or an attempt to measure human-like understanding. We operationalize three hypotheses: H1a, a readable false label attracts the model’s top prediction more than a visually disruptive texture; H1b, CLIP does not reliably prefer a caption with the correct color-to-shape assignment over a word-matched color swap; and H1c, CLIP gives nearly equal similarity to a correct spatial caption and a role-reversed one.

The design follows the controlled-comparison logic of statistical learning: each result is evaluated against a matched visual control, a chance level, or a zero-sensitivity reference rather than interpreted as an isolated accuracy. The completed run supports a striking descriptive contrast for the typography manipulation and near-chance results in the two compositional probes. The small number and synthetic nature of the images require a cautious interpretation, developed in the limitations section.

<!-- PAGEBREAK -->

## 2. Background and Related Work

CLIP is trained to associate images with their textual descriptions using large-scale image–text supervision. Its zero-shot classifier compares an image representation with representations of prompts such as “a photo of a cup,” then ranks the candidate labels (Radford et al., 2021). This scoring procedure is useful for flexible recognition, but it does not guarantee that the model represents every relation expressed in a caption. A label can win because of a correlated cue rather than because the system has resolved every object, property, and relation.

The present questions are closely related to research on compositionality in vision–language models. Yuksekgonul et al. (2023) introduced the Attribution, Relation, and Order (ARO) benchmark to test whether models understand attributes, relations, and word order. Their work motivates minimal-pair evaluation: retain most of a caption while changing the binding or relation that determines its truth. Our project’s H1b and H1c tests are ARO-inspired in this methodological sense. They are **not** experiments on the official ARO benchmark: the run log shows that the Hugging Face dataset could not be used, and the code generated local templated pairs instead.

Spatial reasoning is likewise a distinct challenge from object recognition. Kamath et al. (2023) construct controlled spatial-relation tests and report that vision–language models can struggle with basic relations even when object identities are held fixed. This supports evaluating left–right language separately from the presence of the right nouns. The current H1c probe is much smaller and simpler: two colored shapes are placed on a plain canvas, and the captions reverse the two roles.

The project also computes attention rollout to visualize the vision transformer’s patch-level attention. Rollout aggregates attention across layers and can be a useful exploratory view of information flow (Abnar & Zuidema, 2020). It is not, on its own, a causal explanation of a prediction. A bright region in a heatmap cannot establish that the attended pixels caused a label choice; stronger mechanistic claims would require interventions or attribution validation.

<!-- PAGEBREAK -->

## 3. Project Scope and Experimental Setup

### 3.1 Model and implementation

The evaluated model was the Hugging Face checkpoint `openai/clip-vit-base-patch32`, loaded through the project’s `CLIPWrapper`. For zero-shot classification, the wrapper encodes prompts of the form “a photo of a {label},” computes image–text similarity, multiplies by CLIP’s learned logit scale, and applies a softmax over the candidate labels. The binding and order experiments use normalized image and text embeddings and compare cosine similarity directly. The run used CPU inference and seed 42. The first run downloaded the model checkpoint; subsequent runs can use the local Hugging Face cache.

The implementation separates synthetic data generation, model scoring, statistical summaries, visualization, experiment orchestration, and the Gradio demonstration. `run_experiment.py` loads the model once, runs H1a–H1c, and writes per-trial CSV files, JSON summaries, and plots under `results/`. `build_report.py` uses those outputs to make a presentation dashboard and a sample attention heatmap. The app provides an “About” tab, a live-camera classification tab, and a before/after text-overlay tab. These software artifacts make the probe easy to demonstrate and rerun, but the app is not itself additional experimental evidence.

### 3.2 Data actually used

No external image dataset was used in the completed run. H1a’s base set consisted of five built-in 224 × 224 PIL renders labeled apple, banana, cup, car, and cat; no user-supplied photographs were present. The typography sweep crossed three label sizes (small, medium, large) with two contrast settings (low, high), at the center position. This produced 5 × 3 × 2 = 30 manipulated trials. Each had a matched random RGB texture patch placed over the same text bounding box.

For H1b and H1c, the run log explicitly reports “Using offline templated ARO pairs.” Each subset contained 60 locally rendered examples. H1b used two colored shapes and a negative caption that reassigned the colors. H1c used two differently colored circles and captions that reversed which color was described as left of the other. Thus, these results concern this particular template generator and model checkpoint, not official ARO test-set performance.

<!-- PAGEBREAK -->

## 4. Experimental Procedures

### 4.1 H1a: lexical override

For each base render, CLIP first predicted one of five object labels using the prompt template described above. For each of six size-by-contrast conditions, the generator selected a false label different from the image’s nominal label, printed it on the image, and created a noise-control image by replacing the same bounding box with random texture. The primary descriptive outcome was whether the false label became CLIP’s top-ranked class. We also recorded whether the clean and manipulated top predictions matched the nominal object, the noise-control prediction, confidence values, and the condition metadata.

The text and noise conditions were matched in location and approximate bounding-box dimensions, but they were not pixel-identical controls: the legible text has structured strokes and the noise patch is a random RGB field. The contrast manipulation also changes rendering: “low” draws semi-transparent white text, while “high” uses black text. Consequently, this is a useful demonstration of lexical sensitivity, not a fully isolated estimate of the causal effect of semantic readability independent of all visual properties.

### 4.2 H1b: attribute binding

Each synthetic image placed a colored cube or sphere on the left and another colored shape on the right. The correct caption named the two color–shape combinations; the negative caption contained the same colors and shapes but swapped the color assignments. CLIP scored both captions against the same image. A trial counted as a correct win only when the correct-caption cosine similarity was strictly greater than the swapped-caption similarity; ties did not count as wins. Pairwise accuracy was compared with 0.50 using a two-sided exact binomial test.

### 4.3 H1c: role order

Each image showed a red, blue, green, or yellow circle at each of two horizontal positions. The positive caption stated which color was left of the other, while the negative reversed the roles. The trial-level sensitivity score was the image–text similarity for the correct caption minus the similarity for the reversed caption. Positive scores indicate a preference for the correct relation; scores near zero indicate little measured separation. The project used a one-sided Wilcoxon signed-rank test of scores greater than zero and a percentile bootstrap interval for the mean.

<!-- PAGEBREAK -->

## 5. Statistical Analysis and Reproducibility

All experiments used a fixed seed of 42 for sampling and synthetic generation. The bootstrap utility used 2,000 resamples and percentile 95% intervals. For H1a, the reported interval resampled the 30 trial rows; for H1b and H1c, it resampled the 60 pair rows. These intervals describe variation under the implemented row-resampling scheme. In H1a, rows are clustered within only five underlying images, so the trial-level bootstrap treats repeated conditions as more independent than they are and should not be read as a population-level uncertainty interval.

The H1a exact McNemar test compared clean and manipulated **top-1 correctness relative to each image’s nominal label** across the 30 image-condition rows. It is not a direct paired significance test of “text versus noise” flip rates. The text-versus-noise result is therefore reported as an observed descriptive contrast (28/30 versus 2/30), while the McNemar p-value is identified with its actual tested outcome. The code also repeats each image’s same clean prediction across its six conditions. This dependence further limits the nominal p-value’s inferential meaning.

The H1b two-sided exact binomial test evaluates whether the correct caption wins more often than a 50% chance baseline. A nonsignificant result does not prove that the accuracy equals chance; a formal equivalence test with a prespecified margin and a larger, appropriately sampled dataset would be needed to support that claim. The JSON hypothesis record stores a p-value of 1.0 when the code labels the result “near chance,” even though the actual binomial test returned p = .3663. This paper reports the computed test result, not the verdict-encoding value.

The H1c one-sided Wilcoxon test asks whether scores are systematically positive. Failure to reject that directional null does not establish that the effect is exactly zero. The bootstrap interval and descriptive win rate help characterize the observed scale, but no equivalence threshold was prespecified for the main analysis. All statistical inferences are exploratory because of small samples, synthetic stimuli, repeated measures, and the absence of independent replication.

For reproducibility, run `python run_experiment.py` from the project directory, then `python build_report.py`. The first experiment run requires an internet connection to retrieve the model if it is not cached; the generated image sets do not require downloads. The saved CSVs are the trial-level record for the run described here.

<!-- PAGEBREAK -->

## 6. Results

### 6.1 Summary

| Probe | Trials | Observed result | Reference / test |
|---|---:|---|---|
| H1a: false-word top-1 flip | 30 | 28/30 (93.3%); 95% row-bootstrap CI [83.3%, 100%] | Noise control: 2/30 (6.7%); clean-vs-manipulated correctness McNemar p = 3.05 × 10⁻⁵ |
| H1b: correct color binding | 60 | 26/60 wins (43.3%); 95% bootstrap CI [31.7%, 56.7%] | Chance = 50%; exact binomial p = .366 |
| H1c: correct spatial order | 60 | 30/60 wins (50.0%); mean score = −0.00092; 95% bootstrap CI [−0.00273, 0.00091] | Wilcoxon, one-sided score > 0: p = .954 |

### 6.2 Typography manipulation

In the 30 H1a conditions, the false word became the top prediction in 28 cases; the same false label won in two of the matched texture controls. The observed difference is 86.7 percentage points. The rate was 100% for small text and 90% for both medium and large text; it was 100% for high contrast and 86.7% for low contrast. These small cell counts are descriptive and do not establish a stable dose–response relationship.

Across the repeated rows, the nominal clean-label prediction was correct in 18 cases, compared with two manipulated cases. The exact McNemar test returned p = 3.05 × 10⁻⁵ (16 discordant clean-correct-to-manipulated-incorrect pairs and zero in the opposite direction). This is evidence of a change in top-1 correctness under the manipulation in this generated sample. Because the rows repeat five images and the test does not directly compare text and noise, it is not a general estimate of real-world text attack success.

![H1a false-label flip rates by size and contrast, compared with the matched noise reference.](../results/flip_rate_by_size.png)

*Figure 1. H1a condition summaries. The exact underlying counts are small; the chart should be read descriptively.*

<!-- PAGEBREAK -->

## 7. Compositional Probes and Demonstration

### 7.1 Attribute binding

CLIP preferred the correct color–shape caption on 26 of 60 trials (43.3%). The mean similarity margin (correct minus swapped) was −0.00059. The two-sided exact binomial test did not reject a 50% win-rate null (p = .3663), and the row-bootstrap 95% interval, [31.7%, 56.7%], includes 50%. The implemented analysis therefore did not detect above-chance preference for the correct binding in these 60 synthetic pairs. It does not show that the model is exactly at chance, nor that CLIP cannot bind attributes under other prompts, images, or datasets.

### 7.2 Word order

The correct caption won 30 of 60 comparisons (50.0%). The mean similarity difference was −0.00092, the median was approximately zero (0.000016), and the 95% bootstrap interval for the mean was [−0.00273, 0.00091]. The one-sided Wilcoxon test for a positive score returned p = .954. These data do not show a positive preference for the correct left–right statement in this setup. Since the test was directional and no equivalence margin was preregistered, the result should be described as a failure to detect the hypothesized positive sensitivity, not proof that word order has no effect.

### 7.3 Attention visualization and local app

The project’s attention module averages heads, adds residual connections, propagates attention across transformer layers, and resizes the resulting patch map to the image. Figure 2 is a qualitative visualization generated by the report builder for a text-overlay example. Attention rollout can suggest regions worth investigating, but it does not demonstrate that the model “read” a word or establish causal importance.

The Gradio app makes the study interactive: a user can submit a camera frame, request a heatmap, or compare predictions before and after a text overlay. It runs locally at `http://127.0.0.1:7860` when started, and requires camera permission only for the live-camera tab. The app was launched and checked in a browser during project verification; this confirms the interface loads, not the validity of the scientific hypotheses.

![Attention-rollout heatmap generated for a text-overlay image.](../results/hero_heatmap.png)

*Figure 2. Qualitative attention-rollout visualization. Interpret as a visualization of model attention, not a causal explanation.*

<!-- PAGEBREAK -->

## 8. Discussion, Limitations, and Conclusion

The strongest observation is the H1a descriptive contrast: in these controlled synthetic renders, a false readable label was associated with a top-1 flip far more often than a random texture occupying the same approximate region. This is consistent with the idea that CLIP can exploit lexical cues. The binding and order results are also consistent with weak compositional discrimination in these particular probes, but their small, template-generated samples cannot establish a general property of CLIP. Taken together, the experiments are best understood as demonstrations that motivate stronger evaluation rather than as definitive estimates of model capability.

Several limitations materially constrain interpretation. First, H1a has only five unique base images, with six conditions repeated on each. All images are simple generated renders rather than natural photographs. H1b and H1c also use plain synthetic scenes, with fixed language templates and 60 cases generated from a small set of colors and shape types. The observed effects may depend on rendering, object familiarity, candidate-label choice, prompt wording, overlay placement, or the particular checkpoint. No human performance baseline, alternate prompt, second random seed, or second CLIP variant was evaluated.

Second, the nominal uncertainty calculations operate on rows, not independent images or stimulus templates. For H1a, treating the 30 rows as independent exaggerates the effective sample size. The reported p-value is based on clean-versus-manipulated correctness, not a direct paired statistical test of the false-text and noise-control flip outcomes. Future work should use many independently sourced photographs, cluster-aware resampling or mixed-effects models, and a paired text-versus-control test. A preregistered equivalence margin would make “near chance” and “order insensitive” claims testable rather than relying on nonsignificance.

Third, attention rollout is a post-hoc visualization, not proof of the internal mechanism. A more persuasive mechanism study would compare patch interventions (for example, occluding text versus object regions), quantify localization against known text masks, and test whether removing the attended cue reverses the prediction. Robustness should also be checked across font, position, wording, image background, and multiple model variants.

Within those limits, the project demonstrates an end-to-end statistical-learning workflow: state falsifiable hypotheses, design controls and minimal pairs, score a pretrained model, report uncertainty and significance tests, inspect trial-level outputs, and communicate the result through plots and a working demo. The main conclusion is appropriately narrow: **this run shows strong sensitivity to printed false labels on five synthetic renders and no detected above-chance preference in two small compositional probes; it does not establish that CLIP universally ignores visual content or language composition.**

### Conclusion

The study provides a reproducible, CPU-runnable starting point for investigating shortcut learning in CLIP. Its central empirical signal is the large observed gap between false-text and texture-control flips. The compositional tests point toward questions worth pursuing, but their evidence remains exploratory. Scaling the stimulus set, improving dependence-aware inference, and validating the attention interpretation are essential next steps before making broader claims.

<!-- PAGEBREAK -->

## References

Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 4190–4197. https://doi.org/10.18653/v1/2020.acl-main.385

Kamath, A., Hessel, J., & Chang, K.-W. (2023). What’s “up” with vision-language models? Investigating their struggle with spatial reasoning. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*. https://arxiv.org/abs/2310.19785

Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *Proceedings of the 38th International Conference on Machine Learning*, 139, 8748–8763. https://arxiv.org/abs/2103.00020

Yuksekgonul, M., Bianchi, F., Kalluri, P., Jurafsky, D., & Zou, J. (2023). When and why vision-language models behave like bags-of-words, and what to do about it? *International Conference on Learning Representations (ICLR 2023, Oral).* https://arxiv.org/abs/2210.01936

### Project materials

The experiments and all trial-level outputs summarized in this paper are in the accompanying project folder: `run_experiment.py`, `build_report.py`, the `src/` modules, and `results/typographic_trials.csv`, `results/binding_trials.csv`, and `results/word_order_trials.csv`. The completed run used locally generated synthetic stimuli for all three probes; no official ARO benchmark records or user photographs were used.
