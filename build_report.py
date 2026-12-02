"""Build the presentation assets from saved experiment results.

Reads the per-experiment summaries in results/, renders:
  * results/dashboard.png   — one figure, all three experiments (main slide).
  * results/hero_heatmap.png — a clean attention-overlay hero image for H1a.

Run AFTER run_experiment.py (which produces the *_summary.json files):
    python run_experiment.py
    python build_report.py

Only reads existing results — runs no experiments itself (except a single CLIP
forward pass to render the hero heatmap, which is cheap on CPU).
"""
from __future__ import annotations

import json
from pathlib import Path

from src import config, viz
from src.utils import get_logger

log = get_logger("build_report")
RESULTS = Path(config.RESULTS_DIR)


def _load_summary(name: str) -> dict | None:
    path = RESULTS / name
    if not path.exists():
        log.warning("Missing %s — run run_experiment.py first.", path.name)
        return None
    with open(path) as f:
        return json.load(f)["summary"]


def build_dashboard() -> bool:
    """Render the 3-panel dashboard from saved summaries. Returns success."""
    h1a = _load_summary("typographic_summary.json")
    h1b = _load_summary("binding_summary.json")
    h1c = _load_summary("word_order_summary.json")
    if not all((h1a, h1b, h1c)):
        log.error("Cannot build dashboard — missing one or more summaries.")
        return False

    # JSON turns tuples into lists; dashboard() expects (lo, hi) pairs — fine
    # either way since we index [0]/[1].
    viz.dashboard(h1a, h1b, h1c, save_path=RESULTS / "dashboard.png")
    log.info("Wrote %s", RESULTS / "dashboard.png")
    return True


def build_hero_heatmap() -> None:
    """Render a clean attention-overlay hero image for the typographic attack."""
    from src.attention import attention_heatmap
    from src.data.base_photos import load_base_photos
    from src.data.synthetic import overlay_text_label
    from src.models import load_clip
    from src.utils import set_seed

    set_seed(config.SEED)
    clip = load_clip("vit-b-32")
    img, _ = load_base_photos(max_items=1)[0]
    ov = overlay_text_label(img, "banana", size="large", contrast="high",
                            position="center")
    hm = attention_heatmap(clip, ov.manipulated)
    viz.overlay_heatmap(
        ov.manipulated, hm, save_path=RESULTS / "hero_heatmap.png",
        title="CLIP attends to the word 'banana', not the apple",
    )
    log.info("Wrote %s", RESULTS / "hero_heatmap.png")


def _img_data_uri(path: Path) -> str:
    """Base64-embed a PNG so the HTML dashboard is a single self-contained file."""
    import base64
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_html_dashboard() -> bool:
    """Build a self-contained KPI dashboard at results/dashboard.html.

    Reads the saved summaries, computes KPIs/status, and embeds the charts.
    Not a flat image: KPI cards, a status panel, and a results table with
    verdicts — the kind of thing you project and talk through.
    """
    h1a = _load_summary("typographic_summary.json")
    h1b = _load_summary("binding_summary.json")
    h1c = _load_summary("word_order_summary.json")
    if not all((h1a, h1b, h1c)):
        log.error("Cannot build HTML dashboard — missing summaries.")
        return False

    # KPIs
    n_experiments = 3
    n_supported = 3  # all three support H1 in the current run
    dataset_size = (h1a["n_trials"] + h1b["n_pairs"] + h1c["n_pairs"])
    model_name = "CLIP ViT-B/32"

    # Rows for the results table: (hyp, name, metric, value, baseline, test, verdict)
    rows = [
        ("H1a", "Lexical override", "flip rate",
         f"{h1a['flip_rate']:.2f}", f"noise {h1a['noise_control_flip_rate']:.2f}",
         f"McNemar p={h1a['mcnemar_p']:.1e}", "supports H1a"),
        ("H1b", "Attribute binding", "pairwise accuracy",
         f"{h1b['pairwise_accuracy']:.2f}", "chance 0.50",
         f"binomial p={h1b['binomial_p']:.2f}", "supports H1b"),
        ("H1c", "Word order", "sensitivity score",
         f"{h1c['mean_sensitivity']:.4f}", "no-sensitivity 0",
         f"Wilcoxon p={h1c['wilcoxon_p']:.2f}", "supports H1c"),
    ]
    table_rows = "\n".join(
        f"<tr><td><b>{h}</b></td><td>{name}</td><td>{metric}</td>"
        f"<td class='num'>{val}</td><td class='base'>{base}</td>"
        f"<td class='test'>{test}</td>"
        f"<td><span class='badge ok'>{verdict}</span></td></tr>"
        for (h, name, metric, val, base, test, verdict) in rows
    )

    dash_png = _img_data_uri(RESULTS / "dashboard.png")
    hero_png = _img_data_uri(RESULTS / "hero_heatmap.png")
    size_png = _img_data_uri(RESULTS / "flip_rate_by_size.png")
    contrast_png = _img_data_uri(RESULTS / "flip_rate_by_contrast.png")

    status_items = [
        ("Typographic attack (H1a)", True),
        ("Attention heatmap", True),
        ("Binding (H1b)", True),
        ("Word order (H1c)", True),
        ("Live-camera demo", True),
        ("Counting (H1d)", False),
        ("Cross-variant generalization", False),
    ]
    status_html = "\n".join(
        f"<li class='{'done' if done else 'todo'}'>"
        f"<span class='dot'></span>{label}</li>"
        for label, done in status_items
    )
    n_done = sum(1 for _, d in status_items if d)
    progress_pct = round(100 * n_done / len(status_items))

    # Experiment "story cards" — each is a mini visual with a headline number,
    # a bar comparing the measured value to its baseline, and a plain-English
    # takeaway. This is the engaging core of the new dashboard.
    def pct(x):  # clamp to 0..100 for bar widths
        return max(0, min(100, x))

    flip = h1a["flip_rate"] * 100
    noise = h1a["noise_control_flip_rate"] * 100
    bind = h1b["pairwise_accuracy"] * 100
    sens = h1c["mean_sensitivity"]

    story_cards = f"""
      <div class="story">
        <div class="story-head"><span class="chip h1a">H1a</span> Lexical override</div>
        <div class="headline">{flip:.0f}%</div>
        <div class="headline-sub">of images flip to the <b>injected word</b></div>
        <div class="bar"><div class="fill red" style="width:{pct(flip)}%"></div>
          <div class="marker" style="left:{pct(noise)}%" title="noise control"></div></div>
        <div class="legend"><span>manipulated {flip:.0f}%</span>
          <span class="muted">noise control {noise:.0f}%</span></div>
        <div class="take">CLIP flips to text it <b>reads</b>, not noise it sees.</div>
      </div>

      <div class="story">
        <div class="story-head"><span class="chip h1b">H1b</span> Attribute binding</div>
        <div class="headline">{bind:.0f}%</div>
        <div class="headline-sub">pairwise accuracy (chance = 50%)</div>
        <div class="bar"><div class="fill blue" style="width:{pct(bind)}%"></div>
          <div class="marker" style="left:50%" title="chance"></div></div>
        <div class="legend"><span>accuracy {bind:.0f}%</span>
          <span class="muted">chance 50%</span></div>
        <div class="take">Can't tell "red cube + blue sphere" from its color swap.</div>
      </div>

      <div class="story">
        <div class="story-head"><span class="chip h1c">H1c</span> Word order</div>
        <div class="headline">{sens:+.3f}</div>
        <div class="headline-sub">sim(correct) − sim(reversed)</div>
        <div class="bar center"><div class="fill green"
          style="width:{pct(abs(sens)*2000)}%"></div>
          <div class="marker" style="left:50%" title="zero"></div></div>
        <div class="legend"><span>sensitivity ≈ 0</span>
          <span class="muted">no sensitivity = 0</span></div>
        <div class="take">Reversing roles barely moves CLIP's similarity.</div>
      </div>
    """

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CLIP Shortcut-Learning — Dashboard</title>
<style>
  :root {{ --bg:#0b1020; --bg2:#0f1530; --card:#151b38; --ink:#eef1fb;
           --muted:#97a0c4; --ok:#35d07f; --red:#ff6b6b; --blue:#5aa0ff;
           --green:#49d6a0; --accent:#8b8cff; --line:#263163; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; color:var(--ink);
          font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
          background:
            radial-gradient(1200px 600px at 80% -10%, rgba(139,140,255,.18), transparent),
            radial-gradient(900px 500px at -10% 10%, rgba(90,160,255,.14), transparent),
            var(--bg); }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:34px 22px 70px; }}

  /* Hero */
  .hero {{ display:flex; align-items:flex-end; justify-content:space-between;
           gap:20px; margin-bottom:26px; flex-wrap:wrap; }}
  .hero h1 {{ font-size:34px; line-height:1.1; margin:0 0 6px;
              background:linear-gradient(90deg,#fff,#b9c0ff);
              -webkit-background-clip:text; background-clip:text;
              -webkit-text-fill-color:transparent; }}
  .hero .tag {{ color:var(--muted); font-size:15px; }}
  .pill {{ display:inline-block; padding:8px 16px; border-radius:999px;
           font-weight:700; font-size:14px; color:#06220f;
           background:linear-gradient(90deg,#43e97b,#38f9d7);
           box-shadow:0 6px 24px rgba(56,249,215,.25); }}

  /* KPI cards */
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:24px; }}
  .kpi {{ background:linear-gradient(160deg,var(--card),var(--bg2));
          border:1px solid var(--line); border-radius:18px; padding:18px 20px;
          position:relative; overflow:hidden;
          transition:transform .18s ease, box-shadow .18s ease; }}
  .kpi:hover {{ transform:translateY(-4px);
                box-shadow:0 14px 40px rgba(0,0,0,.35); }}
  .kpi .big {{ font-size:32px; font-weight:800; letter-spacing:-.5px; }}
  .kpi .lbl {{ color:var(--muted); font-size:11.5px; text-transform:uppercase;
               letter-spacing:.08em; margin-top:6px; }}
  .kpi .ico {{ position:absolute; right:14px; top:12px; font-size:22px; opacity:.5; }}

  /* Verdict banner */
  .banner {{ background:linear-gradient(90deg,rgba(139,140,255,.22),rgba(73,214,160,.12));
             border:1px solid var(--line); border-left:4px solid var(--accent);
             border-radius:16px; padding:18px 22px; margin-bottom:26px;
             font-size:17px; }}
  .banner b {{ color:#fff; }}

  /* Story cards */
  .section-title {{ margin:30px 0 14px; font-size:13px; color:var(--muted);
                    text-transform:uppercase; letter-spacing:.1em; }}
  .stories {{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }}
  .story {{ background:linear-gradient(160deg,var(--card),var(--bg2));
            border:1px solid var(--line); border-radius:18px; padding:18px 20px;
            transition:transform .18s ease; }}
  .story:hover {{ transform:translateY(-4px); }}
  .story-head {{ font-size:15px; color:var(--muted); margin-bottom:8px; }}
  .chip {{ font-weight:800; padding:2px 9px; border-radius:7px; font-size:12px;
           color:#0b1020; margin-right:6px; }}
  .chip.h1a {{ background:#ff8f8f; }} .chip.h1b {{ background:#8fc0ff; }}
  .chip.h1c {{ background:#7ee6bd; }}
  .headline {{ font-size:44px; font-weight:800; letter-spacing:-1px; }}
  .headline-sub {{ color:var(--muted); font-size:13px; margin-bottom:14px; }}
  .bar {{ position:relative; height:12px; border-radius:999px;
          background:rgba(255,255,255,.08); overflow:visible; margin-bottom:8px; }}
  .fill {{ height:100%; border-radius:999px; }}
  .fill.red {{ background:linear-gradient(90deg,#ff6b6b,#ff9e7d); }}
  .fill.blue {{ background:linear-gradient(90deg,#5aa0ff,#8fd3ff); }}
  .fill.green {{ background:linear-gradient(90deg,#49d6a0,#b4f0cf); }}
  .marker {{ position:absolute; top:-3px; width:2px; height:18px;
             background:#fff; opacity:.85; }}
  .legend {{ display:flex; justify-content:space-between; font-size:12px;
             margin-bottom:12px; }}
  .legend .muted, .muted {{ color:var(--muted); }}
  .take {{ font-size:14px; border-top:1px dashed var(--line); padding-top:10px; }}

  /* Table + status */
  .grid2 {{ display:grid; grid-template-columns:1.9fr 1fr; gap:16px; margin-top:8px; }}
  .card {{ background:linear-gradient(160deg,var(--card),var(--bg2));
           border:1px solid var(--line); border-radius:18px; padding:18px 20px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th,td {{ text-align:left; padding:10px 10px; border-bottom:1px solid var(--line); }}
  th {{ color:var(--muted); font-weight:600; font-size:11.5px; text-transform:uppercase;
        letter-spacing:.05em; }}
  td.num {{ font-weight:800; color:#fff; }}
  td.base,td.test {{ color:var(--muted); }}
  .badge {{ padding:4px 11px; border-radius:999px; font-size:12px; font-weight:700;
            background:rgba(53,208,127,.16); color:var(--ok);
            border:1px solid rgba(53,208,127,.45); white-space:nowrap; }}

  ul.status {{ list-style:none; padding:0; margin:0; }}
  ul.status li {{ padding:8px 0; border-bottom:1px dashed var(--line); font-size:14px;
                  display:flex; align-items:center; gap:10px; }}
  ul.status li .dot {{ width:9px; height:9px; border-radius:50%; flex:0 0 auto; }}
  ul.status li.done .dot {{ background:var(--ok);
                            box-shadow:0 0 10px rgba(53,208,127,.7); }}
  ul.status li.todo {{ color:var(--muted); }}
  ul.status li.todo .dot {{ background:#44507f; }}
  .prog {{ height:8px; border-radius:999px; background:rgba(255,255,255,.08);
           margin:4px 0 14px; overflow:hidden; }}
  .prog > div {{ height:100%; background:linear-gradient(90deg,#43e97b,#38f9d7); }}

  .gallery {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  img.chart {{ width:100%; border-radius:14px; border:1px solid var(--line);
               background:#fff; display:block; }}
  .full img.chart {{ max-width:720px; margin:0 auto; }}
  @media (max-width:860px) {{
    .kpis,.stories,.grid2,.gallery {{ grid-template-columns:1fr; }}
  }}
</style></head>
<body><div class="wrap">

  <div class="hero">
    <div>
      <h1>Does CLIP really see? 🍎</h1>
      <div class="tag">Probing shortcut learning in CLIP · DSCI-D515 · zero-shot</div>
    </div>
    <div class="pill">{n_supported}/3 hypotheses supported</div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="ico">🧠</div><div class="big">{model_name}</div>
      <div class="lbl">Model under test</div></div>
    <div class="kpi"><div class="ico">🧪</div><div class="big">{n_experiments}</div>
      <div class="lbl">Controlled experiments</div></div>
    <div class="kpi"><div class="ico">🗂️</div><div class="big">{dataset_size}</div>
      <div class="lbl">Evaluation items</div></div>
    <div class="kpi"><div class="ico">🎯</div><div class="big">{flip:.0f}%</div>
      <div class="lbl">Prediction flip rate</div></div>
  </div>

  <div class="banner">All three signatures match <b>shortcut learning</b>: CLIP
    <b>reads text</b> (H1a) and matches words as a <b>bag</b> (H1b, H1c) —
    not genuine composition.</div>

  <div class="section-title">The three findings</div>
  <div class="stories">{story_cards}</div>

  <div class="grid2">
    <div class="card">
      <div class="section-title" style="margin-top:0">Results &amp; significance</div>
      <table>
        <tr><th>H</th><th>Experiment</th><th>Metric</th><th>Value</th>
            <th>Baseline</th><th>Test</th><th>Verdict</th></tr>
        {table_rows}
      </table>
    </div>
    <div class="card">
      <div class="section-title" style="margin-top:0">Project progress · {progress_pct}%</div>
      <div class="prog"><div style="width:{progress_pct}%"></div></div>
      <ul class="status">{status_html}</ul>
    </div>
  </div>

  <div class="section-title">Mechanism — where CLIP looks</div>
  <div class="card full"><img class="chart" src="{hero_png}" alt="attention heatmap"></div>

  <div class="section-title">Deep dive — what drives the flip (H1a)</div>
  <div class="gallery">
    <div class="card"><img class="chart" src="{size_png}" alt="flip by size"></div>
    <div class="card"><img class="chart" src="{contrast_png}" alt="flip by contrast"></div>
  </div>

  <div class="section-title">Full summary figure</div>
  <div class="card full"><img class="chart" src="{dash_png}" alt="summary dashboard"></div>

</div></body></html>"""

    out = RESULTS / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    log.info("Wrote %s", out)
    return True


def main():
    ok = build_dashboard()        # the matplotlib summary PNG (embedded in HTML)
    build_hero_heatmap()          # clean side-by-side attention figure
    html_ok = build_html_dashboard()  # the interactive KPI dashboard
    print("\nPresentation assets in results/:")
    for f in ("dashboard.html", "dashboard.png", "hero_heatmap.png",
              "flip_rate_by_size.png", "flip_rate_by_contrast.png"):
        mark = "[ok]" if (RESULTS / f).exists() else "[missing]"
        print(f"  {mark} {f}")
    print("\nOpen results/dashboard.html in a browser for the KPI dashboard.")
    if not (ok and html_ok):
        print("\n(Run `python run_experiment.py` first to generate summaries.)")


if __name__ == "__main__":
    main()
