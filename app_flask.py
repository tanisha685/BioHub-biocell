"""
Biohub Cell Lineage Tracker — Flask version.

Drop this file into the project root (same folder as app.py) and run:
    pip install flask
    python app_flask.py
Then open http://127.0.0.1:5000 in your browser.

This reuses the same backend pipeline code in src/biohub/ — only the
UI layer changed from Streamlit to Flask. No GitHub links or repo
metadata are shown anywhere in this UI.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering for a web server, no GUI popups

import numpy as np
import pandas as pd
from flask import Flask, request, redirect, url_for, send_file, render_template_string

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.analysis import run_tracking_pipeline  # noqa: E402
from biohub.config import Config, MATCH_GATE_UM, PIPELINE_VERSION, SCALE  # noqa: E402
from biohub.dataset_catalog import discover_catalog, load_zarr_preview  # noqa: E402
from biohub.export import division_events, to_graph_json, to_lineage_csv  # noqa: E402
from biohub.sample_data import ensure_sample_data, load_sample_volume  # noqa: E402
from biohub.visualization import (  # noqa: E402
    plot_frame_counts,
    plot_lineage_graph,
    plot_lineage_timeline,
    plot_slice_overlay,
    plot_volume_slices,
)

app = Flask(__name__)

# Single shared in-memory state — fine for a local, single-user analysis tool.
STATE = {
    "cfg": Config(),
    "catalog": None,
    "dataset_name": "",
    "selected_entry": None,
    "volume_4d": None,
    "volume_source": None,
    "result": None,
}


def fig_to_png_response(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


BASE_HTML = """
<!doctype html>
<html>
<head>
  <title>Biohub Cell Lineage Tracker</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; }
    nav a { margin-right: 1rem; text-decoration: none; font-weight: 600; }
    fieldset { margin-bottom: 1.5rem; }
    img { max-width: 100%; border: 1px solid #ddd; margin: 0.5rem 0; }
    .metrics span { display: inline-block; margin-right: 1.5rem; font-weight: 600; }
    table { border-collapse: collapse; width: 100%; }
    td, th { border: 1px solid #ddd; padding: 4px 8px; font-size: 0.9rem; }
  </style>
</head>
<body>
  <h1>Biohub Cell Lineage Tracker</h1>
  <nav>
    <a href="{{ url_for('home') }}">Home</a>
    <a href="{{ url_for('dataset') }}">Dataset</a>
    <a href="{{ url_for('pipeline') }}">Pipeline</a>
    <a href="{{ url_for('detection') }}">Detection</a>
    <a href="{{ url_for('lineage') }}">Lineage</a>
    <a href="{{ url_for('lineage_interactive') }}">Interactive View</a>
    <a href="{{ url_for('exports') }}">Exports</a>
  </nav>
  <hr>
  {{ content|safe }}
</body>
</html>
"""


def render(content: str):
    return render_template_string(BASE_HTML, content=content)


@app.route("/")
def home():
    content = f"""
    <p>Interactive analysis for 3D time-lapse fluorescence microscopy volumes
    stored locally as Zarr/GEFF datasets.</p>
    <p>Point <b>Dataset</b> at your downloaded dataset root, load a volume,
    then run the pipeline under <b>Pipeline</b>.</p>
    <div class="metrics">
      <span>Pipeline: v{PIPELINE_VERSION}</span>
      <span>Voxel scale Z: {SCALE[0]} µm</span>
      <span>Match gate: {MATCH_GATE_UM} µm</span>
    </div>
    """
    return render(content)


@app.route("/dataset", methods=["GET", "POST"])
def dataset():
    msg = ""
    if request.method == "POST":
        action = request.form.get("action")
        try:
            if action == "scan":
                root = request.form.get("root", "").strip()
                catalog = discover_catalog(Path(root))
                STATE["catalog"] = catalog
                STATE["cfg"] = STATE["cfg"].copy_with(
                    data_root=catalog.root, train_dir=catalog.train_dir, test_dir=catalog.test_dir
                )
                msg = f"Found {len(catalog.entries)} volumes ({catalog.n_train} train, {catalog.n_test} test)."
            elif action == "load_entry":
                label = request.form.get("label")
                entry = STATE["catalog"].by_label(label)
                vol4d = load_zarr_preview(entry, max_frames=20)
                STATE["selected_entry"] = entry
                STATE["dataset_name"] = entry.name
                STATE["volume_4d"] = vol4d
                STATE["volume_source"] = "biohub"
                msg = f"Loaded {entry.name} ({vol4d.shape[0]} frames)."
            elif action == "load_demo":
                path = ensure_sample_data()
                vol4d = load_sample_volume(path)[:12]
                STATE["volume_4d"] = vol4d
                STATE["volume_source"] = "demo"
                STATE["dataset_name"] = "synthetic_demo"
                STATE["selected_entry"] = None
                msg = "Synthetic demo loaded."
        except Exception as exc:
            msg = f"Error: {exc}"

    rows_html = ""
    if STATE["catalog"] is not None:
        options = "".join(f'<option value="{e.label}">{e.label}</option>' for e in STATE["catalog"].entries)
        rows_html = f"""
        <form method="post">
          <input type="hidden" name="action" value="load_entry">
          <label>Volume: <select name="label">{options}</select></label>
          <button type="submit">Load volume</button>
        </form>
        """

    vol_info = ""
    if STATE["volume_4d"] is not None:
        t, z, y, x = STATE["volume_4d"].shape
        vol_info = f"<p>Loaded volume shape: T={t}, Z={z}, Y={y}, X={x}, source={STATE['volume_source']}</p>"

    content = f"""
    <p>{msg}</p>
    <fieldset>
      <legend>Local Biohub dataset</legend>
      <form method="post">
        <input type="hidden" name="action" value="scan">
        <label>Dataset root directory:
          <input type="text" name="root" size="60" placeholder="/path/to/dataset root">
        </label>
        <button type="submit">Scan dataset</button>
      </form>
      {rows_html}
    </fieldset>
    <fieldset>
      <legend>Synthetic demo</legend>
      <form method="post">
        <input type="hidden" name="action" value="load_demo">
        <button type="submit">Load synthetic demo</button>
      </form>
    </fieldset>
    {vol_info}
    """
    return render(content)


@app.route("/pipeline", methods=["GET", "POST"])
def pipeline():
    cfg = STATE["cfg"]
    msg = ""
    if request.method == "POST":
        cfg = cfg.copy_with(
            thresh_rel=float(request.form.get("thresh_rel", cfg.thresh_rel)),
            max_link_dist_um=float(request.form.get("max_link_dist_um", cfg.max_link_dist_um)),
            div_parent_dist_um=float(request.form.get("div_parent_dist_um", cfg.div_parent_dist_um)),
            div_sister_dist_um=float(request.form.get("div_sister_dist_um", cfg.div_sister_dist_um)),
            detect_divisions="detect_divisions" in request.form,
            prune_isolated_nodes="prune_isolated_nodes" in request.form,
            use_rich_linking="use_rich_linking" in request.form,
        )
        STATE["cfg"] = cfg
        try:
            entry = STATE["selected_entry"]
            name = STATE["dataset_name"] or "dataset"
            if entry is not None and STATE["volume_source"] == "biohub":
                result = run_tracking_pipeline(entry.zarr_path, cfg, dataset_name=name, max_frames=20)
            else:
                vol4d = STATE["volume_4d"]
                if vol4d is None:
                    raise ValueError("No volume loaded — go to Dataset first.")
                result = run_tracking_pipeline(list(vol4d), cfg, dataset_name=name)
            STATE["result"] = result
            msg = f"Done: {result.n_nodes} nodes, {result.n_edges} edges, {result.n_divisions} divisions."
        except Exception as exc:
            msg = f"Pipeline failed: {exc}"

    summary_html = ""
    if STATE["result"] is not None:
        summary_html = f"""
        <p><a href="{url_for('frame_counts_png')}">View detections-per-frame chart</a></p>
        <pre>{json.dumps(STATE['result'].stats, indent=2)}</pre>
        """

    content = f"""
    <p>{msg}</p>
    <form method="post">
      <label>Detection threshold (rel.): <input type="number" step="0.01" name="thresh_rel" value="{cfg.thresh_rel}"></label><br>
      <label>Max link distance (µm): <input type="number" step="0.5" name="max_link_dist_um" value="{cfg.max_link_dist_um}"></label><br>
      <label>Division parent gate (µm): <input type="number" step="0.5" name="div_parent_dist_um" value="{cfg.div_parent_dist_um}"></label><br>
      <label>Division sister gate (µm): <input type="number" step="0.5" name="div_sister_dist_um" value="{cfg.div_sister_dist_um}"></label><br>
      <label><input type="checkbox" name="detect_divisions" {"checked" if cfg.detect_divisions else ""}> Detect divisions</label><br>
      <label><input type="checkbox" name="prune_isolated_nodes" {"checked" if cfg.prune_isolated_nodes else ""}> Prune isolated nodes</label><br>
      <label><input type="checkbox" name="use_rich_linking" {"checked" if cfg.use_rich_linking else ""}> Rich linking cost</label><br><br>
      <button type="submit">Run detection and tracking</button>
    </form>
    {summary_html}
    """
    return render(content)


@app.route("/pipeline/frame_counts.png")
def frame_counts_png():
    result = STATE["result"]
    counts = [len(f.coords) for f in result.frames]
    fig = plot_frame_counts(counts, title="Detections per frame")
    return fig_to_png_response(fig)


@app.route("/detection")
def detection():
    result = STATE["result"]
    vol4d = STATE["volume_4d"]
    if result is None or vol4d is None:
        return render("<p>Run the pipeline first.</p>")

    t_idx = int(request.args.get("t", 0))
    z_idx = int(request.args.get("z", vol4d.shape[1] // 2))
    t_max, z_max = len(result.frames) - 1, vol4d.shape[1] - 1
    t_idx = max(0, min(t_idx, t_max))
    z_idx = max(0, min(z_idx, z_max))

    content = f"""
    <form method="get">
      <label>Frame (0-{t_max}): <input type="number" name="t" value="{t_idx}"></label>
      <label>Z slice (0-{z_max}): <input type="number" name="z" value="{z_idx}"></label>
      <button type="submit">Update</button>
    </form>
    <img src="{url_for('detection_png', t=t_idx, z=z_idx)}">
    """
    return render(content)


@app.route("/detection/overlay.png")
def detection_png():
    result = STATE["result"]
    vol4d = STATE["volume_4d"]
    t_idx = int(request.args.get("t", 0))
    z_idx = int(request.args.get("z", 0))
    frame = result.frames[t_idx]
    fig = plot_slice_overlay(vol4d[t_idx], z_idx, frame.coords, title=f"Detections at t={t_idx}")
    return fig_to_png_response(fig)


def build_node_details(result):
    """Merge node positions with intensity/score/parent-child info for hover tooltips."""
    intensity_map, score_map = {}, {}
    for frame in result.frames:
        for i, nid in enumerate(frame.node_ids):
            intensity_map[nid] = float(frame.intensities[i])
            score_map[nid] = float(frame.scores[i]) if len(frame.scores) else 0.0

    parent_of, children_of = {}, {}
    if not result.edges.empty:
        for row in result.edges.itertuples(index=False):
            parent_of[int(row.target_id)] = int(row.source_id)
            children_of.setdefault(int(row.source_id), []).append(int(row.target_id))

    df = result.nodes.copy()
    df["intensity"] = df["node_id"].map(intensity_map)
    df["score"] = df["node_id"].map(score_map)
    df["parent_id"] = df["node_id"].map(parent_of)
    df["children"] = df["node_id"].map(lambda n: children_of.get(n, []))
    df["is_division_parent"] = df["node_id"].isin(set(parent_of.values()))
    return df


@app.route("/lineage/interactive")
def lineage_interactive():
    import plotly.graph_objects as go

    result = STATE["result"]
    if result is None:
        return render("<p>Run the pipeline first.</p>")

    details = build_node_details(result)

    hover_text = [
        f"Cell #{r.node_id}<br>"
        f"Frame: {r.t}<br>"
        f"Position (z,y,x): {r.z}, {r.y}, {r.x}<br>"
        f"Intensity: {r.intensity:.1f}<br>"
        f"Detection confidence: {r.score:.2f}<br>"
        f"Parent cell: {r.parent_id if pd.notna(r.parent_id) else 'none (start of track)'}<br>"
        f"Children: {r.children if r.children else 'none yet'}"
        for r in details.itertuples(index=False)
    ]

    colors = ["#d62728" if div else "#4C72B0" for div in details["is_division_parent"]]

    fig = go.Figure(data=go.Scatter(
        x=details["t"], y=details["y"],
        mode="markers",
        marker=dict(size=9, color=colors, line=dict(width=1, color="white")),
        text=hover_text,
        hoverinfo="text",
    ))
    fig.update_layout(
        title="Interactive cell view — hover any point for full detail (red = division)",
        xaxis_title="time frame",
        yaxis_title="y position (pixels)",
        height=600,
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    return render(f"<p>Hover over any dot to see that cell's full detail.</p>{chart_html}")


@app.route("/lineage")
def lineage():
    result = STATE["result"]
    if result is None:
        return render("<p>Run the pipeline first.</p>")
    divs = division_events(result)
    if not divs.empty:
        divs = divs.rename(columns={
            "source_id": "Parent cell ID",
            "target_ids": "New daughter cell IDs",
            "n_daughters": "Number of new cells",
        })
        table_html = "<p>Each row means: this parent cell split into these new daughter cells.</p>" + divs.to_html(index=False)
    else:
        table_html = "<p>No division events detected.</p>"
    content = f"""
    <img src="{url_for('lineage_graph_png')}">
    <img src="{url_for('lineage_timeline_png')}">
    <h3>Division events</h3>
    {table_html}
    """
    return render(content)


@app.route("/lineage/graph.png")
def lineage_graph_png():
    fig = plot_lineage_graph(STATE["result"])
    return fig_to_png_response(fig)


@app.route("/lineage/timeline.png")
def lineage_timeline_png():
    fig = plot_lineage_timeline(STATE["result"])
    return fig_to_png_response(fig)


@app.route("/exports")
def exports():
    result = STATE["result"]
    if result is None:
        return render("<p>Run the pipeline first.</p>")
    content = f"""
    <p><a href="{url_for('export_csv')}">Download lineage CSV</a></p>
    <p><a href="{url_for('export_json')}">Download graph JSON</a></p>
    """
    return render(content)


@app.route("/exports/lineage.csv")
def export_csv():
    csv_df = to_lineage_csv(STATE["result"])
    buf = io.BytesIO(csv_df.to_csv().encode())
    buf.seek(0)
    return send_file(buf, mimetype="text/csv", as_attachment=True,
                      download_name=f"{STATE['result'].dataset_name}_lineage.csv")


@app.route("/exports/graph.json")
def export_json():
    graph = to_graph_json(STATE["result"])
    buf = io.BytesIO(json.dumps(graph, indent=2).encode())
    buf.seek(0)
    return send_file(buf, mimetype="application/json", as_attachment=True,
                      download_name=f"{STATE['result'].dataset_name}_graph.json")


if __name__ == "__main__":
    app.run(debug=True, port=5000)