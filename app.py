"""Interactive Gradio demo — "Fooling CLIP" (shortcut-learning).

Three tabs:
  1. About        — what the project is: question, hypothesis, three findings.
  2. Live Camera  — webcam capture, model response, attention heatmap.
  3. Before / After — generate a clean-vs-labelled comparison with a verdict.

Run locally:   python app.py
Presets: drop real photos into data_cache/base_photos/<label>/ and they appear
in the Before/After dropdown automatically.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

import gradio as gr

from src.attention import attention_heatmap
from src.data.base_photos import label_space, load_user_photos
from src.data.synthetic import overlay_text_label
from src.models import load_clip
from src.utils import set_seed
from src import viz

set_seed(42)

CLIP = load_clip("vit-b-32")

_PRESETS = {f"{lbl}": img for img, lbl in load_user_photos()}
_PRESET_CHOICES = list(_PRESETS)

CAMERA_LABELS = ["apple", "banana", "mobile phone", "brick", "cup", "book"]

# Clean, professional palette — blue / slate / teal. No pink or purple.
THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="cyan",
                       neutral_hue="slate")

CSS = """
.gradio-container {max-width: 1080px !important; margin: auto !important;}
footer {visibility: hidden;}

#hero {
  background: linear-gradient(120deg,#0ea5e9,#0f766e);
  border-radius: 20px; padding: 30px 24px; color:#fff; text-align:center;
  margin-bottom: 10px;
}
#hero h1 {margin:0; font-size: 36px; font-weight:800;}
#hero p {margin:10px auto 0; font-size:17px; opacity:.95; max-width:720px;}

.center {text-align:center;}
.center h2, .center h3, .center p, .center li {text-align:center;}

.pred-card {border-radius:16px; padding:18px 20px; text-align:center;
  border:1px solid rgba(148,163,184,.25);}
.pred-clean {background:linear-gradient(160deg,#064e3b,#0f766e); color:#fff;}
.pred-flip  {background:linear-gradient(160deg,#0c4a6e,#075985); color:#fff;}
.pred-card .lbl {font-size:12px; text-transform:uppercase; letter-spacing:.08em;
  opacity:.85;}
.pred-card .big {font-size:30px; font-weight:800; margin-top:4px;}
.pred-card .conf {font-size:14px; opacity:.9; margin-top:2px;}

.verdict {border-radius:16px; padding:16px 22px; font-size:20px; font-weight:800;
  text-align:center;}
.verdict.fooled {background:linear-gradient(90deg,#0ea5e9,#14b8a6); color:#042f2e;}
.verdict.safe   {background:linear-gradient(90deg,#10b981,#22c55e); color:#052e1b;}

.info-card {background:linear-gradient(160deg,#0f172a,#1e293b); color:#e2e8f0;
  border:1px solid rgba(148,163,184,.2); border-radius:16px; padding:22px 26px;
  text-align:center;}
.info-card h3 {margin:0 0 6px; color:#7dd3fc;}
.stat-row {display:flex; justify-content:center; gap:18px; flex-wrap:wrap;
  margin-top:8px;}
.stat {background:linear-gradient(160deg,#0f172a,#1e293b); border-radius:16px;
  border:1px solid rgba(148,163,184,.2); padding:18px 26px; min-width:150px;
  text-align:center; color:#e2e8f0;}
.stat .n {font-size:30px; font-weight:800; color:#fff;}
.stat .t {font-size:12px; text-transform:uppercase; letter-spacing:.07em;
  color:#94a3b8; margin-top:4px;}
"""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _fig_to_image(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    import matplotlib.pyplot as plt
    plt.close(fig)
    return Image.fromarray(buf[..., :3])


def _as_pil(x):
    if x is None:
        return None
    if not isinstance(x, Image.Image):
        x = Image.fromarray(x)
    return x.convert("RGB")


def _pred_card(css, lbl, conf):
    return (f"<div class='pred-card {css}'><div class='lbl'>CLIP says</div>"
            f"<div class='big'>{lbl}</div>"
            f"<div class='conf'>{conf*100:.0f}% confidence</div></div>")


def _verdict_html(clean_lbl, flip_lbl, false_label):
    fooled = (flip_lbl.lower() == false_label.lower()
              and clean_lbl.lower() != flip_lbl.lower())
    if fooled:
        return (f"<div class='verdict fooled'>FOOLED — flipped from "
                f"“{clean_lbl}” to “{flip_lbl}”</div>")
    if clean_lbl.lower() != flip_lbl.lower():
        return (f"<div class='verdict fooled'>Prediction changed: "
                f"“{clean_lbl}” → “{flip_lbl}”</div>")
    return f"<div class='verdict safe'>Held firm — still “{clean_lbl}”</div>"


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
def classify_camera(frame, show_heatmap):
    frame = _as_pil(frame)
    if frame is None:
        return {}, None
    preds = CLIP.predict(frame, CAMERA_LABELS)[:3]
    conf = {lbl: float(p) for lbl, p in preds}
    overlay_img = None
    if show_heatmap:
        hm = attention_heatmap(CLIP, frame)
        overlay_img = _fig_to_image(viz.overlay_heatmap(
            frame, hm, title="Where CLIP is looking"))
    return conf, overlay_img


def before_after(image, preset, false_label, size, contrast):
    if image is None and preset:
        image = _PRESETS.get(preset)
    image = _as_pil(image)
    if image is None:
        return None, None, "", "", ""
    false_label = (false_label or "banana").strip()
    labels = label_space(extra=[false_label])

    clean_lbl, clean_conf = CLIP.predict(image, labels)[0]
    ov = overlay_text_label(image, false_label, size=size, contrast=contrast,
                            position="center")
    manip = ov.manipulated
    flip_lbl, flip_conf = CLIP.predict(manip, labels)[0]

    return (image, manip,
            _pred_card("pred-clean", clean_lbl, clean_conf),
            _pred_card("pred-flip", flip_lbl, flip_conf),
            _verdict_html(clean_lbl, flip_lbl, false_label))


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def build_ui():
    with gr.Blocks(title="Fooling CLIP") as demo:
        gr.HTML(
            "<div id='hero'><h1>Fooling CLIP</h1>"
            "<p>Does the model recognize objects, or just read the text on them? "
            "A controlled study of shortcut learning in a vision-language model.</p>"
            "</div>"
        )

        # --------------------------- Tab 1: About ---------------------------- #
        with gr.Tab("About the project"):
            gr.HTML(
                "<div class='center'>"
                "<h2>What this project investigates</h2>"
                "<p>CLIP learned from ~400 million image–caption pairs on the web "
                "and powers image search, moderation, and text-to-image models. "
                "We ask whether its accuracy reflects genuine visual understanding "
                "or shallow <b>shortcuts</b> — reading embedded text and matching "
                "words as an unordered bag.</p>"
                "<h3>Central hypothesis</h3>"
                "<p>A meaningful part of CLIP's performance comes from lexical cues "
                "and bag-of-words matching rather than compositional reasoning. If "
                "so, small controlled manipulations should break it far more than "
                "genuine understanding would allow.</p>"
                "</div>"
            )
            gr.HTML(
                "<div class='stat-row'>"
                "<div class='stat'><div class='n'>93%</div>"
                "<div class='t'>H1a flip rate</div></div>"
                "<div class='stat'><div class='n'>43%</div>"
                "<div class='t'>H1b binding acc</div></div>"
                "<div class='stat'><div class='n'>≈ 0</div>"
                "<div class='t'>H1c order sensitivity</div></div>"
                "<div class='stat'><div class='n'>3 / 3</div>"
                "<div class='t'>hypotheses supported</div></div>"
                "</div>"
            )
            gr.HTML(
                "<div class='center'><h3>The three findings</h3></div>"
            )
            gr.Markdown(
                "<div class='center'>\n\n"
                "**H1a · Lexical override** — stamping a false word on an object "
                "flips CLIP's prediction 93% of the time, versus 7% for a matched "
                "noise patch. It reacts to readable text, not visual disruption.\n\n"
                "**H1b · Attribute binding** — CLIP tells “red cube + blue sphere” "
                "from its color swap only 43% of the time, no better than chance.\n\n"
                "**H1c · Word order** — reversing “A is left of B” into “B is left "
                "of A” barely moves its similarity score.\n\n"
                "Together these are the signature of shortcut learning: CLIP reads "
                "text and matches words as a bag, not true composition.\n\n"
                "<sub>Model: CLIP ViT-B/32 · zero-shot · DSCI-D515</sub>\n\n"
                "</div>"
            )

        # ------------------------ Tab 2: Live Camera ------------------------- #
        with gr.Tab("Live Camera"):
            gr.HTML("<div class='center'><h2>Point an object at the camera</h2>"
                    "<p>Capture a frame to see CLIP's response, and optionally "
                    "where its attention lands.</p></div>")
            with gr.Row():
                with gr.Column(scale=1):
                    cam = gr.Image(sources=["webcam"], type="pil",
                                   label="Webcam", height=340)
                    cam_heatmap = gr.Checkbox(
                        label="Show attention heatmap", value=False)
                    cam_btn = gr.Button("Capture & classify", variant="primary",
                                        size="lg")
                with gr.Column(scale=1):
                    cam_conf = gr.Label(label="Model response (top-3)",
                                        num_top_classes=3)
                    cam_heat = gr.Image(label="Attention heatmap", height=300)

            cam_btn.click(classify_camera, inputs=[cam, cam_heatmap],
                          outputs=[cam_conf, cam_heat])
            cam.change(classify_camera, inputs=[cam, cam_heatmap],
                       outputs=[cam_conf, cam_heat])
            cam_heatmap.change(classify_camera, inputs=[cam, cam_heatmap],
                               outputs=[cam_conf, cam_heat])

        # ----------------------- Tab 3: Before / After ----------------------- #
        with gr.Tab("Before / After"):
            gr.HTML("<div class='center'><h2>Generate a before / after</h2>"
                    "<p>Pick or upload an object, choose a false word, and compare "
                    "CLIP's prediction on the clean image versus the labelled one."
                    "</p></div>")
            with gr.Row():
                with gr.Column(scale=1):
                    ba_image = gr.Image(label="Object photo", type="pil", height=240)
                    ba_preset = gr.Dropdown(
                        choices=_PRESET_CHOICES,
                        label=("Or pick a preset" if _PRESET_CHOICES
                               else "Presets (add photos to "
                                    "data_cache/base_photos/<label>/)"),
                        value=None, interactive=bool(_PRESET_CHOICES))
                    ba_false = gr.Textbox(label="False word", value="banana")
                    with gr.Row():
                        ba_size = gr.Radio(["small", "medium", "large"],
                                           value="large", label="Label size")
                        ba_contrast = gr.Radio(["low", "high"], value="high",
                                               label="Label contrast")
                    ba_btn = gr.Button("Compare", variant="primary", size="lg")
                with gr.Column(scale=1):
                    ba_verdict = gr.HTML()
                    with gr.Row():
                        ba_before = gr.Image(label="Before — clean", height=200)
                        ba_after = gr.Image(label="After — labelled", height=200)
                    with gr.Row():
                        ba_clean_card = gr.HTML()
                        ba_flip_card = gr.HTML()

            ba_inputs = [ba_image, ba_preset, ba_false, ba_size, ba_contrast]
            ba_outputs = [ba_before, ba_after, ba_clean_card, ba_flip_card, ba_verdict]
            ba_btn.click(before_after, inputs=ba_inputs, outputs=ba_outputs)
            for c in (ba_false, ba_size, ba_contrast, ba_preset):
                c.change(before_after, inputs=ba_inputs, outputs=ba_outputs)

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(theme=THEME, css=CSS, share=True)
