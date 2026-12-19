#!/usr/bin/env python3
"""
Generate 3D benchmark artwork for the repo / website.

Reads benchmarks/results/summary.json and renders:
  - docs/art/benchmarks_3d.png : 3D scatter (log params × latency × throughput)
  - docs/art/benchmarks_3d_bars.png : 3D bar chart of latency by field

Usage:
    python scripts/make_art.py
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np

ROOT = Path(__file__).parent.parent
SUMMARY = ROOT / "benchmarks" / "results" / "summary.json"
OUT_DIR = ROOT / "docs" / "art"

FIELD_COLORS = {
    "02_deep_learning_foundations": "#4ade80",
    "03_cnn": "#7aa2ff",
    "05_transformers_llm": "#9b7aff",
    "12_efficient_compression": "#ff7ab6",
}
DEFAULT_COLOR = "#20c6a5"


def load_rows():
    if not SUMMARY.exists():
        raise SystemExit(f"missing {SUMMARY}; run scripts/benchmark_all.py first")
    data = json.loads(SUMMARY.read_text())
    rows = [r for r in data.get("results", []) if r.get("status") == "ok"]
    return rows


def plot_3d_scatter(rows, out_path: Path):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(12, 8), facecolor="#0f1220")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f1220")

    xs, ys, zs, sizes, colors, labels = [], [], [], [], [], []
    for r in rows:
        p = r["params"]
        lat = max(r["latency_mean_ms"], 1e-3)
        thr = max(r["throughput_samples_per_sec"], 1e-3)
        xs.append(math.log10(max(p, 1)))
        ys.append(math.log10(lat))
        zs.append(math.log10(thr))
        sizes.append(40 + 8 * math.log10(max(p, 1) / 1e3 + 1))
        field = r["paper"].split("/")[0]
        colors.append(FIELD_COLORS.get(field, DEFAULT_COLOR))
        labels.append(r.get("title") or r["paper"])

    scatter = ax.scatter(xs, ys, zs, s=sizes, c=colors, alpha=0.9, edgecolors="white", linewidths=0.4, depthshade=True)

    # grid & panes
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#171a2b")
        axis.pane.set_edgecolor("#2a2f49")
        axis._axinfo["grid"]["color"] = "#2a2f49"
        axis._axinfo["grid"]["linewidth"] = 0.5
        axis.label.set_color("#9aa3b8")
    ax.tick_params(colors="#9aa3b8", labelsize=8)

    ax.set_xlabel("log10(params)", color="#9aa3b8", labelpad=10)
    ax.set_ylabel("log10(latency ms)", color="#9aa3b8", labelpad=10)
    ax.set_zlabel("log10(throughput samples/s)", color="#9aa3b8", labelpad=10)
    ax.set_title("Paper to Code — model benchmark cloud (3D)", color="#e6e8f0", fontsize=14, pad=18)
    ax.view_init(elev=24, azim=-58)

    # legend for fields
    handles = []
    for field, color in FIELD_COLORS.items():
        handles.append(plt.Line2D([0], [0], marker="o", linestyle="", color=color,
                                  label=field.split("_", 1)[-1].replace("_", " "), markersize=8))
    leg = ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="#171a2b", edgecolor="#2a2f49", labelcolor="#e6e8f0", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", out_path)


def plot_3d_bars(rows, out_path: Path):
    plt.style.use("dark_background")
    # aggregate mean latency per field
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["paper"].split("/")[0]].append(r["latency_mean_ms"])
    fields = sorted(buckets)
    means = [float(np.mean(buckets[f])) for f in fields]
    counts = [len(buckets[f]) for f in fields]
    colors = [FIELD_COLORS.get(f, DEFAULT_COLOR) for f in fields]

    fig = plt.figure(figsize=(11, 7), facecolor="#0f1220")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f1220")
    xpos = np.arange(len(fields))
    ypos = np.zeros(len(fields))
    bar_width = 0.55
    bar_depth = 0.6
    zpos = np.zeros(len(fields))
    ax.bar3d(xpos, ypos, zpos, bar_width, bar_depth,
             [math.log10(max(m, 1e-3)) for m in means],
             color=colors, alpha=0.9, edgecolor="#0f1220", shade=True)

    ax.set_xticks(xpos + bar_width / 2)
    ax.set_xticklabels([f.split("_", 1)[-1].replace("_", " ") for f in fields],
                       rotation=18, ha="right", fontsize=9, color="#9aa3b8")
    ax.set_yticks([])
    ax.set_zlabel("log10(mean latency ms)", color="#9aa3b8", labelpad=10)
    ax.tick_params(colors="#9aa3b8", labelsize=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#171a2b")
        axis.pane.set_edgecolor("#2a2f49")
        axis._axinfo["grid"]["color"] = "#2a2f49"
        axis._axinfo["grid"]["linewidth"] = 0.5
    ax.set_title("Paper to Code — mean smoke latency by field (3D bars)", color="#e6e8f0", fontsize=13, pad=16)
    ax.view_init(elev=22, azim=-52)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", out_path)


def main():
    rows = load_rows()
    plot_3d_scatter(rows, OUT_DIR / "benchmarks_3d.png")
    plot_3d_bars(rows, OUT_DIR / "benchmarks_3d_bars.png")


if __name__ == "__main__":
    main()
