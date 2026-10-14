"""Figures and numbers of the paper, drawn from stored results only.

    python scripts/make_paper_figures.py --out <folder for the figures> [--only dataset results ...] [--skip-runtime]

Nothing is trained here. Every figure is computed from the predictions, curves and features
that the experiment scripts stored, and every number the paper quotes is also written to
numbers.json next to the figures folder, so that the text can be checked against it.
The drawings of signers are keypoints only; no frame of a recording is read.
"""
import argparse
import collections
import csv
import json
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import Bbox, ScaledTranslation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_openset as ro  # noqa: E402
import summarize  # noqa: E402
import summarize_fewsigner  # noqa: E402

from ethsl import data, datasets, folds, manifest, metrics, paths  # noqa: E402

TAG = "v0.1"
MODELS = [   # configuration, name in the figures, the same name on two lines
    ("kp_s_hm_wlasl_aslc_autsl", "Keypoint transformer, pretrained (proposed)", "Keypoint transformer,\npretrained (proposed)"),
    ("kp_transformer_rtmw", "Keypoint transformer, from scratch", "Keypoint transformer,\nfrom scratch"),
    ("conv_bigru_tuned", "Conv2D+BiGRU, tuned", "Conv2D+BiGRU,\ntuned"),
    ("conv_bigru_as_described", "Conv2D+BiGRU, as described", "Conv2D+BiGRU,\nas described"),
    ("gonfa_gru_tuned", "Stacked GRU, tuned", "Stacked GRU,\ntuned"),
]
NAMES = {name: label for name, label, _ in MODELS}
TWO_LINES = {name: two for name, _, two in MODELS}
PROPOSED, SCRATCH = "kp_s_hm_wlasl_aslc_autsl", "kp_transformer_rtmw"
FOUR = [PROPOSED, SCRATCH, "conv_bigru_tuned", "conv_bigru_as_described"]
T_975_DF4 = 2.776
N = {}          # every number the paper quotes

# One design for all figures. A colour has one meaning throughout.
WIDTH, NARROW, EDGE = 6.38, 4.6, 0.06          # inches: the text width of the manuscript (16.2 cm), so that nothing is scaled in print; the margin inside a figure
TITLE, LABEL, SMALL, CELL = 9, 8, 7.5, 6.5          # points: panel titles, axis labels, everything else, numbers in matrix cells
FONTS = ["Liberation Sans", "Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"]
COLORS = {PROPOSED: "#0B5D4B", SCRATCH: "#58A593", "conv_bigru_tuned": "#2C5F8A", "conv_bigru_as_described": "#8DB1D3", "gonfa_gru_tuned": "#8C9199"}
CONTRAST = "#D9730D"               # the control in a comparison: random split, mirrored clips, inputs without the sign, withheld signs, a wrong answer
INK, MUTED, GRID, CHANCE, PLAIN = "#1F2933", "#52606D", "#E4E7EB", "#9AA5B1", "#CBD2D9"     # PLAIN fills what has no role of its own
DEEP = "#1F4E79"                   # dark end of the one sequential scale; also counts of clips and signs
SEQUENTIAL = LinearSegmentedColormap.from_list("white_to_blue", ["#FFFFFF", DEEP])
RIGHT_HAND, LEFT_HAND = COLORS["conv_bigru_tuned"], CONTRAST
DASHED = (0, (5, 1.6))
LINES = {PROPOSED: "-", SCRATCH: "-", "conv_bigru_tuned": DASHED, "conv_bigru_as_described": DASHED}     # the family of a model is also told by its line, for print without colour
BACK = {"boxstyle": "square,pad=0.05", "facecolor": "white", "edgecolor": "none"}          # behind a number or a note inside a panel, so that no grid line runs through it
OPAQUE = {"frameon": True, "facecolor": "white", "edgecolor": "none", "framealpha": 1, "borderpad": 0.3}     # the same for a legend inside a panel

BODY_EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
FACE_LINES = [(23, 39, False), (40, 44, False), (45, 49, False), (50, 53, False), (54, 58, False),
              (59, 64, True), (65, 70, True), (71, 82, True), (83, 90, True)]


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": SMALL, "axes.titlesize": TITLE, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 9, "axes.labelsize": LABEL, "legend.fontsize": SMALL, "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.4, "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.5, "legend.labelspacing": 0.35,
        "legend.columnspacing": 1.4, "legend.borderpad": 0, "figure.dpi": 150, "savefig.bbox": "standard", "pdf.fonttype": 42,
        "text.hinting": "no_hinting"})          # text is then measured before saving as the PDF writer measures it


def panels(rows, cols, height, width=WIDTH, **kw):
    """Figure of exactly this size in inches; the layout engine fits the panels and whatever is written around them."""
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=EDGE, h_pad=0.05, wspace=0.05, hspace=0.04)
    return fig, axes


def footnote(fig, text):
    """Small grey explanation under all panels of a figure; the layout engine keeps room for it."""
    return fig.supxlabel(text, x=EDGE / fig.get_figwidth(), ha="left", fontsize=SMALL, color=MUTED, linespacing=1.25)


def height_only(artist, ax):
    """What is written under a panel takes room in the layout by its height alone. It may be wider than the panel;
    were its width counted too, the layout engine would make the panel narrower for it, a little more at every drawing."""
    measure = artist.get_tightbbox

    def as_wide_as_the_panel(renderer=None):
        box = measure(renderer)
        return box if box is None or not box.width > 0 else Bbox.from_extents(ax.bbox.x0, box.y0, ax.bbox.x1, box.y1)
    artist.get_tightbbox = as_wide_as_the_panel
    return artist


def note(ax, text, points=-30, above=False, **kw):
    """Small grey explanation under a panel (or above it), so that the caption need not carry it."""
    kw = {"fontsize": SMALL, "color": MUTED, "ha": "left", "va": "bottom" if above else "top", "linespacing": 1.25, "gid": "flush", **kw}
    return height_only(ax.annotate(text, (0, 1 if above else 0), xycoords="axes fraction", xytext=(0, points), textcoords="offset points",
                                   annotation_clip=False, **kw), ax)


def legend_below(ax, handles, points=-32, **kw):
    """Legend so many points under a panel; like the notes and the title it starts where the tick labels start (see flush_left)."""
    drop = ScaledTranslation(0, points / 72, ax.figure.dpi_scale_trans)
    legend = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 0), bbox_transform=ax.transAxes + drop, borderaxespad=0, **kw)
    legend.set_gid("flush")
    return height_only(legend, ax)


def bar_grid(ax, axis):
    ax.grid(axis=axis)
    ax.tick_params(axis="y" if axis == "x" else "x", length=0)


def heat(ax, values, vmin, vmax, text, fontsize=SMALL, lines="white"):
    """Cells shaded on the one sequential scale, with the value written in each (white on dark cells)."""
    across, down = np.arange(values.shape[1] + 1) - 0.5, np.arange(values.shape[0] + 1) - 0.5
    ax.pcolormesh(across, down, values, cmap=SEQUENTIAL, vmin=vmin, vmax=vmax, edgecolors=lines, linewidth=0.8)
    for i, j in np.ndindex(*values.shape):
        r, g, b, _ = SEQUENTIAL((values[i, j] - vmin) / (vmax - vmin))
        ax.text(j, i, text(values[i, j]), ha="center", va="center_baseline", fontsize=fontsize,
                color="white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.50 else INK)
    ax.set_ylim(down[-1], down[0])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def label_edge(fig, ax):
    """From the left edge of a panel to where its tick labels start, in inches (negative). A length and not a share
    of the panel, so that it holds however wide the layout makes the panel when the file is written."""
    edge = ax.yaxis.get_tightbbox(fig.canvas.get_renderer())
    return 0.0 if edge is None else min(0.0, edge.x0 - ax.bbox.x0) / fig.dpi


def flush_left(fig):
    """Titles, and the notes and legends under a panel, start where the tick labels of the panel start."""
    fig.draw_without_rendering()
    for ax in fig.axes:
        if not ax.axison:
            continue
        shift = label_edge(fig, ax)
        move = ScaledTranslation(shift, 0, fig.dpi_scale_trans)
        if ax.get_title(loc="left"):
            title = ax.set_title(ax.get_title(loc="left"))
            title.set_transform(title.get_transform() + move)
        for t in ax.texts:
            if t.get_gid() == "flush":
                t.xyann = (72 * shift, t.xyann[1])
        legend = ax.get_legend()
        if legend is not None and legend.get_gid() == "flush":
            drop = (legend.get_bbox_to_anchor().y0 - ax.bbox.y0) / fig.dpi
            legend.set_bbox_to_anchor((0, 0), transform=ax.transAxes + ScaledTranslation(shift, drop, fig.dpi_scale_trans))


def save(fig, out, name):
    flush_left(fig)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name, flush=True)


def softmax(z):
    z = z.astype(np.float64) - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


SHORT_NAMES = {"I am passing stool mixed with blood": "stool mixed with blood", "night": "night (late night)"}      # the second keeps signs 2 and 3 apart


def short(name):
    plain = re.sub(r"\s*\([^)]*\)", "", name).strip()
    return SHORT_NAMES.get(plain, plain)


# ---- the Ethiopian data ----------------------------------------------------------------------
def ethsl():
    spec = datasets.ETHSL
    rows_all = manifest.load(spec.manifest)
    classes = folds.complete_classes(rows_all, spec.main_signers, 4)     # as in run_nested_loso.py; 3 to 7 give the same signs
    rows = folds.select(rows_all, spec.main_signers, classes)
    with open(paths.METADATA / "glosses.tsv", encoding="utf-8", newline="") as f:
        table = {int(r["index"]): r for r in csv.DictReader(f, delimiter="\t")}
    return spec, rows_all, rows, classes, table


def load_runs():
    runs = {}
    for name, _, _ in MODELS + [("gonfa_gru_as_published", "", "")]:
        run = summarize.load(name, TAG)
        if run is not None:
            runs[name] = run
    return runs


def run_metrics(run, n_classes):
    correct = summarize.correct_table(run)
    macro = metrics.signer_macro(correct)
    vals = np.array(list(macro["per_signer"].values()))
    top3, top5, f1 = [], [], []
    confusion = np.zeros((n_classes, n_classes))
    for per_signer in run["seeds"].values():
        for d in per_signer.values():
            top3.append(metrics.topk_correct(d["logits"], d["y"], 3).mean())
            top5.append(metrics.topk_correct(d["logits"], d["y"], 5).mean())
            f1.append(metrics.macro_f1(d["logits"].argmax(1), d["y"], n_classes))
            np.add.at(confusion, (d["y"], d["logits"].argmax(1)), 1)
    return {"run": run["id"], "seeds": len(run["seeds"]), "trained": bool(run["trained"]),
            "top1": macro["signer_macro"], "half_width": float(T_975_DF4 * vals.std(ddof=1) / np.sqrt(len(vals))),
            "per_signer": {int(s): float(v) for s, v in sorted(macro["per_signer"].items())},
            "worst": macro["worst_signer"], "between_signer_sd": macro["between_signer_sd"], "seed_sd": macro["seed_sd"],
            "top3": float(np.mean(top3)), "top5": float(np.mean(top5)), "macro_f1": float(np.mean(f1)),
            "confusion": confusion, "correct": correct}


def random_split(name, run_id):
    """Random-split accuracy of the run with this identity only (runs of other code versions are not pooled)."""
    found = [json.loads(p.read_text()) for p in (paths.RUNS / name / f"{TAG}_randomsplit" / run_id).glob("seed*/result.json")]
    found = [r for r in found if r["trained"]]
    return (float(np.mean([r["test_top1"] for r in found])), len(found)) if found else (None, 0)


def fig_dataset(out):
    spec, rows_all, rows, classes, table = ethsl()
    signers = list(spec.main_signers)
    counts = np.array([[sum(r["class_idx"] == c and r["signer_id"] == s for r in rows) for s in signers] for c in classes])
    seconds = np.array([r["n_frames"] / r["fps"] for r in rows])
    frames = np.array([r["n_frames"] for r in rows])
    N["dataset"] = {
        "classes": len(classes), "clips": len(rows), "signers": len(signers), "chance": 1 / len(classes),
        "clips_per_signer": {f"Signer {i + 1}": int(counts[:, i].sum()) for i in range(len(signers))},
        "clips_per_class_min_max": [int(counts.sum(1).min()), int(counts.sum(1).max())],
        "clips_per_class_signer_min_max": [int(counts.min()), int(counts.max())],
        "frames_min_median_max": [int(frames.min()), float(np.median(frames)), int(frames.max())],
        "seconds_min_median_max": [float(seconds.min()), float(np.median(seconds)), float(seconds.max())],
        "resolution": sorted({f"{r['width']}x{r['height']}" for r in rows}), "fps": sorted({float(r["fps"]) for r in rows}),
        "backdrops": dict(collections.Counter(r["backdrop"] for r in rows)),
        "annotated_clips": len(rows_all), "annotated_classes": len({r["class_idx"] for r in rows_all}),
        "annotated_signers": len({r["signer_id"] for r in rows_all}),
        "on_disk_usable": sum(bool(r["usable"]) for r in rows_all),
        "probe_signer_clips_in_classes": sum(bool(r["usable"]) and r["signer_id"] in spec.probe_signers and r["class_idx"] in classes for r in rows_all),
        "signs": [{"position": i + 1, "class_index": c, "english": table[c]["english"], "type": table[c]["type"],
                   "domain": table[c]["clinical_domain"], "urgent": table[c]["red_flag"], "clips": int(counts[i].sum())}
                  for i, c in enumerate(classes)],
        "vocabulary_by_type": dict(collections.Counter(r["type"] for r in table.values())),
        "vocabulary_by_domain": dict(collections.Counter(r["clinical_domain"] for r in table.values())),
        "vocabulary_urgent": dict(collections.Counter(r["red_flag"] for r in table.values())),
    }
    from ethsl import keypoints
    mp, rt = data.load_landmarks(rows, spec.features / "mediapipe_holistic"), data.load_landmarks(rows, spec.features / "rtmw")
    N["hands_found"] = {}
    for i, s_ in enumerate(signers):          # share of frames in which each extractor finds each hand, per signer
        mine = [r["clip_id"] for r in rows if r["signer_id"] == s_]
        parts = [keypoints.parts_from_rtmw(rt[c]) for c in mine]
        N["hands_found"][f"Signer {i + 1}"] = {
            "mediapipe_left": float(np.mean([mp[c]["present"][:, 2].mean() for c in mine])),
            "mediapipe_right": float(np.mean([mp[c]["present"][:, 3].mean() for c in mine])),
            "rtmw_left": float(np.mean([q["lh_found"].mean() for q in parts])),
            "rtmw_right": float(np.mean([q["rh_found"].mean() for q in parts]))}
    fig, axes = panels(1, 3, 3.1, gridspec_kw={"width_ratios": [1.0, 1.45, 1.4]})
    ax = axes[0]
    heat(ax, counts, counts.min() - 3, counts.max() + 7, str)
    ax.set_xticks(range(len(signers)), range(1, len(signers) + 1))
    ax.set_yticks(range(len(classes)), [short(table[c]["english"]) + (" *" if table[c]["red_flag"] == "yes" else "") for c in classes])
    ax.set_xlabel("Signer")
    ax.set_title("(a) Clips per sign and signer")
    note(ax, "* sign for an urgent symptom", -32)
    ax = axes[1]
    ax.hist(seconds, bins=np.arange(1.0, 6.25, 0.25), color=DEEP, edgecolor="white", linewidth=0.5)
    ax.axvline(np.median(seconds), color=INK, linestyle=(0, (4, 2)), linewidth=0.9)
    ax.set_ylim(0, 1.16 * ax.get_ylim()[1])
    ax.text(np.median(seconds) + 0.12, 0.985 * ax.get_ylim()[1], f"median {np.median(seconds):.1f} s", va="top")
    ax.grid(axis="y")
    ax.set_xlabel("Clip length (s)")
    ax.set_ylabel("Clips")
    ax.set_title("(b) Clip length")
    ax = axes[2]
    word = lambda t: "time expression" if t == "temporal word" else t          # noqa: E731
    by_type = collections.Counter(word(r["type"]) for r in table.values())
    used = collections.Counter(word(table[c]["type"]) for c in classes)
    order = [k for k, _ in by_type.most_common()]
    ax.barh(range(len(order)), [by_type[k] for k in order], color=SEQUENTIAL(0.22), height=0.62, label="annotated")
    ax.barh(range(len(order)), [used.get(k, 0) for k in order], color=DEEP, height=0.62, label="evaluated here")
    for i, k in enumerate(order):
        ax.text(by_type[k] + 0.8, i, f"{used.get(k, 0)} of {by_type[k]}", va="center_baseline", bbox=BACK)
    ax.set_xlim(0, max(by_type.values()) * 1.36)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    bar_grid(ax, "x")
    ax.set_xlabel("Signs")
    ax.set_title("(c) Vocabulary by sign type")
    legend_below(ax, None, ncol=2, handlelength=1.0, handleheight=0.9)
    save(fig, out, "fig_dataset")


def skeleton_box(lm):
    """Frame around everything the clip shows above the hips: left, top, right, bottom in pixels."""
    k, s = lm["kpts"], lm["scores"]
    keep = np.ones(133, bool)
    keep[11:23] = False
    pts = k[:, keep][s[:, keep] >= 3.0]
    x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    pad = 0.08 * max(x1 - x0, y1 - y0)
    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def draw_skeleton(ax, lm, f, box=None, lw=1.0):
    size = np.asarray(lm["size"], float)
    k, s = lm["kpts"], lm["scores"]
    if box is None:
        box = skeleton_box(lm)
    p, sc = k[f], s[f]
    for a, b in BODY_EDGES:
        if sc[a] >= 3.0 and sc[b] >= 3.0:
            ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=INK, linewidth=1.6 * lw, solid_capstyle="round")
    for a, b, closed in FACE_LINES:
        if (sc[a:b + 1] >= 3.0).all():
            idx = list(range(a, b + 1)) + ([a] if closed else [])
            ax.plot(p[idx, 0], p[idx, 1], color=CHANCE, linewidth=0.6 * lw)
    for start, wrist, color in ((91, 9, LEFT_HAND), (112, 10, RIGHT_HAND)):
        if sc[start:start + 21].mean() < 3.5:
            continue
        if sc[wrist] >= 3.0:
            ax.plot([p[wrist, 0], p[start, 0]], [p[wrist, 1], p[start, 1]], color=INK, linewidth=1.6 * lw)
        for a, b in HAND_EDGES:
            ax.plot([p[start + a, 0], p[start + b, 0]], [p[start + a, 1], p[start + b, 1]], color=color, linewidth=0.9 * lw, solid_capstyle="round")
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[3], box[1])
    ax.set_aspect("equal")
    ax.axis("off")
    return box, size


def hand_handles():
    return [Line2D([], [], color=RIGHT_HAND, linewidth=1.6, label="signer's right hand"),
            Line2D([], [], color=LEFT_HAND, linewidth=1.6, label="signer's left hand")]


def fig_keypoints(out):
    spec, _, rows, classes, table = ethsl()
    signer = spec.main_signers[2]
    wanted = [c for c in classes if table[c]["english"].startswith(("my heart", "cough mixed", "Thursday", "my back hurts"))]
    picks = []
    for c in wanted:
        clip = sorted((r for r in rows if r["class_idx"] == c and r["signer_id"] == signer), key=lambda r: r["clip_id"])[0]
        picks.append((c, clip))
    lms = data.load_landmarks([r for _, r in picks], spec.features / "rtmw")
    cols = 6
    boxes = [skeleton_box(lms[clip["clip_id"]]) for _, clip in picks]
    widest = max(b[2] - b[0] for b in boxes)          # one scale for all rows: the same signer is drawn at the same size
    boxes = [((b[0] + b[2] - widest) / 2, b[1], (b[0] + b[2] + widest) / 2, b[3]) for b in boxes]
    edge, head, above, below = 0.04, 0.3, 0.24, 0.24          # inches: side margin, legend strip, room for a sign name, room for the frame numbers
    cell = (WIDTH - 2 * edge) / cols
    drawn = 0.8 * cell
    heights = [drawn * (b[3] - b[1]) / widest for b in boxes]
    total = head + sum(heights) + len(picks) * (above + below)
    fig = plt.figure(figsize=(WIDTH, total))
    fig.legend(handles=hand_handles(), loc="upper right", bbox_to_anchor=(1 - edge / WIDTH, 1 - 0.05 / total), ncol=2, borderaxespad=0)
    fig.text(edge / WIDTH, 1 - 0.05 / total, "Signer 3. Keypoints only: the classifier receives these points and no image.", color=MUTED, va="top")
    y = total - head
    for i, (c, clip) in enumerate(picks):
        lm = lms[clip["clip_id"]]
        frames = np.linspace(0.12, 0.88, cols) * (len(lm["kpts"]) - 1)
        y -= above
        fig.text(edge / WIDTH, (y + 0.05) / total, short(table[c]["english"]), fontsize=TITLE, fontweight="bold", va="bottom")
        for j, f in enumerate(frames.astype(int)):
            ax = fig.add_axes([(edge + j * cell + (cell - drawn) / 2) / WIDTH, (y - heights[i]) / total, drawn / WIDTH, heights[i] / total])
            draw_skeleton(ax, lm, f, boxes[i])
            ax.text(0.5, -0.03, f"frame {f + 1} of {len(lm['kpts'])}", transform=ax.transAxes, ha="center", va="top", color=MUTED)
        y -= heights[i] + below
    save(fig, out, "fig_keypoints")
    N["keypoint_figure"] = {"signer": "Signer 3", "signs": [table[c]["english"] for c, _ in picks]}


def fig_results(out, runs, m):
    spec, _, rows, classes, table = ethsl()
    order = [name for name, _, _ in MODELS if name in m]
    fig, axes = panels(1, 2, 2.8, gridspec_kw={"width_ratios": [1.75, 1.0]})
    ax = axes[0]
    for i, name in enumerate(order):
        r = m[name]
        ax.barh(i, 100 * r["top1"], color=COLORS[name], height=0.62, zorder=2)
        ax.errorbar(100 * r["top1"], i, xerr=100 * r["half_width"], color=INK, capsize=2.5, linewidth=0.9, capthick=0.9, zorder=4)
        ax.scatter([100 * v for v in r["per_signer"].values()], [i] * 5, s=13, color="white", edgecolor=INK, linewidth=0.6, zorder=5)
        split, _ = random_split(name, r["run"])
        if split is not None:
            ax.scatter([100 * split], [i + 0.31], marker="D", s=20, color=CONTRAST, edgecolor="white", linewidth=0.5, zorder=6)
        ax.text(108, i, f"{100 * r['top1']:.1f}", va="center_baseline", ha="left")
    ax.axvline(100 / len(classes), color=CHANCE, linestyle=(0, (4, 2)), linewidth=0.9, zorder=3)
    ax.set_yticks(range(len(order)), [two for name, _, two in MODELS if name in m])
    ax.set_xlim(0, 119)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_ylim(len(order) - 0.5, -0.5)
    bar_grid(ax, "x")
    ax.set_xlabel("Top-1 accuracy on held-out signers (%)")
    ax.set_title("(a) Accuracy on held-out signers")
    legend_below(ax, [
        Line2D([], [], linestyle="none", marker="o", markersize=3.8, color="white", markeredgecolor=INK, markeredgewidth=0.6, label="one held-out signer"),
        Line2D([], [], color=INK, linewidth=0.9, marker="|", markersize=5, markeredgewidth=0.9, label="95% interval over the five signers"),
        Line2D([], [], linestyle="none", marker="D", markersize=4.2, color=CONTRAST, label="same model, random split of the clips"),
        Line2D([], [], color=CHANCE, linestyle=(0, (4, 2)), linewidth=0.9, label=f"guessing ({100 / len(classes):.1f}%)")], ncol=2)
    ax = axes[1]
    grid = np.array([[100 * m[n]["per_signer"][s] for s in spec.main_signers] for n in order])
    heat(ax, grid, 50, 100, lambda v: f"{v:.1f}")
    ax.set_xticks(range(5), range(1, 6))
    ax.set_yticks([])
    ax.set_xlabel("Held-out signer")
    ax.set_title("(b) Accuracy by signer (%)")
    note(ax, "Rows: the models of (a),\nin the same order.\nDarker cells: higher accuracy.", -32)
    save(fig, out, "fig_results")

    gloss_by_signer = {s: next(iter(runs[order[0]]["seeds"].values()))[s]["y"] for s in spec.main_signers}
    N["ethsl"] = {}
    for name in list(m):
        r = m[name]
        split, n_split = random_split(name, r["run"])
        N["ethsl"][name] = {k: r[k] for k in ("run", "seeds", "trained", "top1", "half_width", "per_signer", "worst",
                                              "between_signer_sd", "seed_sd", "top3", "top5", "macro_f1")}
        N["ethsl"][name].update({"random_split": split, "random_split_runs": n_split,
                                 "random_split_minus_loso": None if split is None else split - r["top1"]})
    sessions = summarize.class_sessions(runs[order[0]]["classes"])
    for name in list(m):
        within, chance = [], []
        for per_signer in runs[name]["seeds"].values():
            for d in per_signer.values():
                w, c = summarize.within_session(d["logits"], d["y"], sessions)
                within.append(w)
                chance.append(c)
        N["ethsl"][name].update({"within_session_top1": float(np.nanmean(within)), "within_session_chance": float(np.nanmean(chance))})
    N["sessions_of_the_signs"] = len(set(sessions))
    N["ethsl_paired"] = {}
    for a, b in (("kp_s_hm_wlasl_aslc_autsl", "kp_transformer_rtmw"), ("kp_s_hm_wlasl_aslc_autsl", "conv_bigru_tuned"),
                 ("kp_s_hm_wlasl_aslc_autsl", "conv_bigru_as_described"), ("kp_transformer_rtmw", "conv_bigru_tuned"),
                 ("conv_bigru_tuned", "conv_bigru_as_described"), ("kp_s_hm_wlasl_aslc_autsl", "gonfa_gru_tuned")):
        if a in m and b in m and m[a]["seeds"] and m[b]["seeds"]:
            cmp = metrics.paired_comparison(m[a]["correct"], m[b]["correct"], gloss_by_signer, margin=0.03)
            N["ethsl_paired"][f"{a} minus {b}"] = {
                "mean_diff": cmp["mean_diff"], "ci95": list(cmp["ci95"]), "signers_improved": cmp["signers_improved"],
                "per_signer_diff": {int(s): float(d) for s, d in cmp["per_signer_diff"].items()}, "passes_margin": bool(cmp["passes_margin"])}


def fig_confusion(out, m):
    _, _, _, classes, table = ethsl()
    show = [("kp_s_hm_wlasl_aslc_autsl", "(a) Keypoint transformer, pretrained (proposed)"), ("conv_bigru_tuned", "(b) Conv2D+BiGRU, tuned"),
            ("conv_bigru_as_described", "(c) Conv2D+BiGRU, as described")]
    fig, axes = panels(2, 2, 6.35)
    for ax, (name, title) in zip(axes.flat, show):
        c = m[name]["confusion"]
        share = c / c.sum(axis=1, keepdims=True)
        heat(ax, share, 0, 1, lambda v: f"{100 * v:.0f}" if v >= 0.03 else "", fontsize=CELL, lines=GRID)
        ax.set_xticks(range(len(classes)), range(1, len(classes) + 1))
        ax.set_yticks(range(len(classes)), range(1, len(classes) + 1))        # signs are numbered as in the table of signs
        ax.set_title(title)
        ax.set_xlabel("Answer of the model (sign number)")
        ax.set_ylabel("Sign shown (sign number)")
    ax = axes[1, 1]            # the key to the numbers, so that the matrices can be read without the table of signs
    ax.axis("off")
    ax.set_xlim(0, 1)
    depth = len(classes) + 8.6          # the key is laid out in lines of text, one sign to a line
    ax.set_ylim(depth - 0.4, -0.4)
    fig.draw_without_rendering()            # the key starts under the title of the panel above it
    move = ScaledTranslation(label_edge(fig, axes[0, 1]), 0, fig.dpi_scale_trans)
    title = ax.set_title("(d) Sign numbers")
    title.set_transform(title.get_transform() + move)
    for i, c in enumerate(classes):
        ax.text(0.07, i + 0.5, i + 1, ha="right", va="center_baseline", transform=ax.transData + move)
        ax.text(0.11, i + 0.5, short(table[c]["english"]) + (" *" if table[c]["red_flag"] == "yes" else ""), va="center_baseline", transform=ax.transData + move)
    for i, line in enumerate(("* sign for an urgent symptom", "Cells: per cent of the clips of the sign shown,", "over held-out signers and seeds.",
                              "Values under 3% are not written.", "Each row adds up to 100.")):
        ax.text(0, len(classes) + 1.0 + i + 0.4 * (i > 0), line, color=MUTED, va="center_baseline", transform=ax.transData + move)
    scale = ax.inset_axes([0, 1.45 / depth, 0.5, 0.55 / depth], transform=ax.transAxes + move)
    scale.imshow(np.linspace(0, 100, 101)[None], cmap=SEQUENTIAL, vmin=0, vmax=100, aspect="auto", extent=(0, 100, 0, 1))
    scale.set_xticks([0, 50, 100], ["0", "50", "100% of the clips"])
    scale.set_yticks([])
    scale.tick_params(length=2, colors=MUTED)
    for side in scale.spines.values():
        side.set_visible(True)
        side.set_color(GRID)
    save(fig, out, "fig_confusion")
    N["confusion_share"] = {"signs": [table[c]["english"] for c in classes],
                            "rows_shown_columns_answered": {name: (r["confusion"] / r["confusion"].sum(axis=1, keepdims=True)).tolist() for name, r in m.items()}}
    N["confusion_top"] = {}
    for name, _ in show:
        c = m[name]["confusion"]
        share = c / c.sum(axis=1, keepdims=True)
        pairs = sorted(((share[i, j], i, j) for i in range(len(classes)) for j in range(len(classes)) if i != j and c[i, j]), reverse=True)[:5]
        N["confusion_top"][name] = [{"shown": table[classes[i]]["english"], "answered": table[classes[j]]["english"], "share": float(v)} for v, i, j in pairs]


def fig_per_class(out, m):
    _, _, _, classes, table = ethsl()
    order = [n for n in ("kp_s_hm_wlasl_aslc_autsl", "kp_transformer_rtmw", "conv_bigru_tuned", "conv_bigru_as_described") if n in m]
    recall = {n: np.diag(m[n]["confusion"]) / m[n]["confusion"].sum(axis=1) for n in order}
    fig, ax = panels(1, 1, 3.7)
    x = np.arange(len(classes))
    width = 0.8 / len(order)
    for k, n in enumerate(order):
        ax.bar(x + (k - (len(order) - 1) / 2) * width, 100 * recall[n], 0.88 * width, color=COLORS[n], label=TWO_LINES[n])
    for i, v in enumerate(100 * recall[order[0]]):          # a number ends at the right edge of its bar, so that it reaches into the gap between the groups and not over a bar
        ax.text(i - (len(order) - 1) / 2 * width + 0.44 * width, v + 0.8, f"{v:.0f}", ha="right", va="bottom", bbox=BACK)
    labels = [short(table[c]["english"]) + (" *" if table[c]["red_flag"] == "yes" else "") for c in classes]
    ax.set_xticks(x, labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y")
    ax.set_ylabel("Recall on held-out signers (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.spines["left"].set_bounds(0, 100)
    ax.set_xlim(-0.75, len(classes) - 0.4)          # room on the left for the number of the first bar
    fig.legend(loc="outside upper left", ncol=len(order), handlelength=1.0, handleheight=0.9, columnspacing=2.0)
    note(ax, "Bars of a sign in the order of the legend. Numbers: recall of the proposed model. * sign for an urgent symptom.", 6, above=True)
    save(fig, out, "fig_per_class")
    N["per_class_recall"] = {n: {table[c]["english"]: float(recall[n][i]) for i, c in enumerate(classes)} for n in order}
    urgent = np.array([table[c]["red_flag"] == "yes" for c in classes])
    types = [table[c]["type"] for c in classes]
    N["urgent"], N["by_type"] = {}, {}
    for n in order:
        c = m[n]["confusion"]
        u = c[urgent]
        N["urgent"][n] = {"clips": float(u.sum()), "exact": float(np.diag(c)[urgent].sum() / u.sum()),
                          "other_urgent": float((u[:, urgent].sum() - np.diag(c)[urgent].sum()) / u.sum()),
                          "missed": float(u[:, ~urgent].sum() / u.sum()),
                          "false_alarm": float(c[~urgent][:, urgent].sum() / c[~urgent].sum())}
        N["by_type"][n] = {t: float(sum(c[i, i] for i in range(len(classes)) if types[i] == t) / sum(c[i].sum() for i in range(len(classes)) if types[i] == t))
                           for t in sorted(set(types))}
    N["urgent_signs"] = [table[c]["english"] for c in classes if table[c]["red_flag"] == "yes"]


def fig_curves(out, runs):
    show = [(name, NAMES[name]) for name in FOUR]
    fig, axes = panels(1, 2, 3.0, gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    N["epochs_selected"] = {}
    for name, label in show:
        if name not in runs:
            continue
        base = paths.RUNS / name / TAG / runs[name]["id"]
        curves = [np.load(f).mean(axis=0) for f in sorted(base.glob("seed*/outer*/inner_curves.npy"))]
        longest = min(len(c) for c in curves)
        mean = np.mean([c[:longest] for c in curves], axis=0)
        ax.plot(np.arange(1, longest + 1), 100 * mean, color=COLORS[name], linestyle=LINES[name], label=TWO_LINES[name])
        chosen = [r["selected_epochs"] for r in runs[name]["results"]]
        N["epochs_selected"][name] = {"min": int(min(chosen)), "median": float(np.median(chosen)), "max": int(max(chosen)),
                                      "epochs_to_90pct_of_final": int(np.argmax(mean >= 0.9 * mean[-5:].mean()) + 1)}
    ax.grid(axis="y")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy on validation signers (%)")
    ax.set_title("(a) Validation accuracy during training")
    ax.legend(loc="lower right", borderaxespad=0.8, labelspacing=0.55, handlelength=2.6, **OPAQUE)
    ax.set_ylim(0, 100)
    ax.set_xlim(0, None)
    note(ax, "Lines: mean over the folds and seeds. Conv2D+BiGRU, as\ndescribed, is trained for 60 epochs, the others for 100.")
    ax = axes[1]
    shown = [n for n, _ in show if n in runs]
    data_ = [[r["selected_epochs"] for r in runs[n]["results"]] for n in shown]
    parts = ax.boxplot(data_, orientation="horizontal", patch_artist=True, widths=0.5, whis=(0, 100), medianprops={"linewidth": 0},
                       boxprops={"linewidth": 0}, whiskerprops={"linewidth": 1.0}, capprops={"linewidth": 1.0})
    for k, n in enumerate(shown):
        parts["boxes"][k].set_facecolor(COLORS[n])
        for line in parts["whiskers"][2 * k:2 * k + 2] + parts["caps"][2 * k:2 * k + 2]:
            line.set_color(COLORS[n])
        ax.scatter([np.median(data_[k])], [k + 1], s=14, color="white", edgecolor=INK, linewidth=0.6, zorder=4)      # a dot can be read at the edge of a box, a line cannot
        ax.text(max(data_[k]) + 3, k + 1, f"{np.median(data_[k]):.0f}", va="center_baseline", bbox=BACK)
    ax.set_yticks(range(1, len(shown) + 1), [two for n, _, two in MODELS if n in shown])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.14 * max(max(d) for d in data_))
    bar_grid(ax, "x")
    ax.set_xlabel("Epochs chosen for a fold")
    ax.set_title("(b) Training length chosen")
    note(ax, "Box: middle half of the folds. White dot and\nnumber: median. Whiskers: lowest and highest.")
    save(fig, out, "fig_curves")


def fig_calibration(out, runs):
    show = [(name, NAMES[name]) for name in FOUR]
    fig, axes = panels(1, 2, 3.0)
    N["calibration"] = {}
    for name, label in show:
        if name not in runs:
            continue
        conf, ok = [], []
        for per_signer in runs[name]["seeds"].values():
            for d in per_signer.values():
                p = softmax(d["logits"])
                conf.append(p.max(axis=1))
                ok.append(p.argmax(axis=1) == d["y"])
        conf, ok = np.concatenate(conf), np.concatenate(ok)
        bins = np.linspace(0, 1, 11)
        which = np.clip(np.digitize(conf, bins) - 1, 0, 9)
        ece = sum((which == b).mean() * abs(ok[which == b].mean() - conf[which == b].mean()) for b in range(10) if (which == b).any())
        order = np.argsort(-conf)
        coverage = np.arange(1, len(conf) + 1) / len(conf)
        acc = np.cumsum(ok[order]) / np.arange(1, len(conf) + 1)
        axes[1].plot(100 * coverage, 100 * acc, color=COLORS[name], linestyle=LINES[name], label=TWO_LINES[name])
        at = {f"{int(100 * c)}": float(acc[int(np.ceil(c * len(conf))) - 1]) for c in (0.5, 0.8, 0.9, 1.0)}
        N["calibration"][name] = {"ece": float(ece), "mean_confidence": float(conf.mean()), "accuracy_pooled": float(ok.mean()), "accuracy_at_coverage": at}
        if name == "kp_s_hm_wlasl_aslc_autsl":
            xs = [100 * conf[which == b].mean() for b in range(10) if (which == b).sum() >= 5]
            ys = [100 * ok[which == b].mean() for b in range(10) if (which == b).sum() >= 5]
            ns = [(which == b).sum() for b in range(10) if (which == b).sum() >= 5]
            axes[0].plot([0, 100], [0, 100], color=CHANCE, linestyle=(0, (4, 2)), linewidth=0.9, label="confidence equal to accuracy")
            size = [14 + 120 * n_ / max(ns) for n_ in ns]          # the area of a point grows with its clips, so that a point of few clips weighs little
            axes[0].plot(xs, ys, color=COLORS[name], linewidth=0.9, zorder=2)
            axes[0].scatter(xs, ys, s=size, color=COLORS[name], edgecolor="white", linewidth=0.6, zorder=3)
            for k, (x_, y_, n_) in enumerate(zip(xs, ys, ns)):          # each number goes where neither the curve nor the diagonal passes
                rising = k > 0 and y_ > ys[k - 1] + 5
                r = np.sqrt(size[k] / np.pi)
                if k == len(xs) - 1 or ys[k + 1] < y_ - 5:
                    where = {"xytext": (0, r + 2.5), "ha": "center", "va": "bottom"}
                elif not rising:
                    where = {"xytext": (0, -r - 3.5), "ha": "center", "va": "top"}
                elif y_ >= x_:
                    where = {"xytext": (-r - 2, 2), "ha": "right", "va": "bottom"}
                else:
                    where = {"xytext": (r + 3, -2), "ha": "left", "va": "top"}
                axes[0].annotate(str(n_), (x_, y_), textcoords="offset points", color=MUTED, bbox=BACK, **where)
            note(axes[0], "One point for each tenth of the confidence scale with at\nleast five clips; the area of a point and the number beside\n"
                 f"it give the clips behind it. Expected calibration error {100 * ece:.1f}%.")
    axes[0].set_xlabel("Confidence: highest class probability (%)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("(a) Reliability of the proposed model")
    axes[0].set_xlim(0, 102)
    axes[0].set_ylim(0, 116)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].spines["left"].set_bounds(0, 100)
    axes[0].grid(True)
    axes[0].legend(handles=[Line2D([], [], color=COLORS[PROPOSED], linewidth=0.9, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=0.6,
                                   label=TWO_LINES[PROPOSED]), axes[0].get_legend_handles_labels()[0][0]],
                   loc="upper left", borderaxespad=0.5, labelspacing=0.55, **OPAQUE)
    axes[1].set_xlabel("Clips answered, most confident first (%)")
    axes[1].set_ylabel("Accuracy on the answered clips (%)")
    axes[1].set_title("(b) Referring low-confidence clips")
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(70, 100.6)
    axes[1].grid(axis="y")
    axes[1].legend(loc="lower left", borderaxespad=0.8, labelspacing=0.55, handlelength=2.6, **OPAQUE)
    note(axes[1], "Clips are ranked by the confidence of the model; those\nleft unanswered would be referred to a person.\nThe vertical axis starts at 70%.")
    save(fig, out, "fig_calibration")


def fig_examples(out, runs):
    spec, _, rows, classes, table = ethsl()
    show = [(name, two) for name, _, two in MODELS if name in FOUR]
    seed = "seed0"
    by_clip = {}
    for name, _ in show:
        for s, d in runs[name]["seeds"][seed].items():
            p = softmax(d["logits"])
            for i, clip in enumerate(d["clip_ids"]):
                by_clip.setdefault(str(clip), {})[name] = (p[i], int(d["y"][i]), s)
    ids = sorted(by_clip)
    truth_of = lambda c: by_clip[c][show[0][0]][1]                        # noqa: E731
    ok = lambda c, n: by_clip[c][n][0].argmax() == by_clip[c][n][1]      # noqa: E731
    cases = [("every model correct", lambda c: all(ok(c, n) for n, _ in show)),
             ("only the keypoint models correct", lambda c: ok(c, show[0][0]) and ok(c, show[1][0]) and not ok(c, show[2][0]) and not ok(c, show[3][0])),
             ("proposed model wrong", lambda c: not ok(c, show[0][0]) and ok(c, show[2][0]))]
    picks, used = [], set()
    for why, test in cases:                    # the first clip, in order of clip id, of a sign not shown yet
        clip = next(c for c in ids if test(c) and truth_of(c) not in used)
        used.add(truth_of(clip))
        picks.append((clip, why))
    row_of = {r["clip_id"]: r for r in rows}
    lms = data.load_landmarks([row_of[c] for c, _ in picks], spec.features / "rtmw")
    edge, left, gap, head, row, between, foot = 0.04, 1.2, 0.12, 0.5, 1.32, 0.22, 0.7      # inches: a table of three recordings by four models
    pitch = (WIDTH - 2 * edge - left - gap) / len(show)
    total = head + len(picks) * row + (len(picks) - 1) * between + foot
    fig = plt.figure(figsize=(WIDTH, total))
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH, y / total, w / WIDTH, h / total])      # noqa: E731
    for x, label in [(edge, "Held-out recording\n(two frames)")] + [(edge + left + gap + j * pitch, label) for j, (_, label) in enumerate(show)]:
        for k, line in enumerate(label.split("\n")):          # line by line, so that the second lines stand on one baseline whatever their letters
            fig.text(x / WIDTH, 1 - (0.17 + 0.15 * k) / total, line, fontsize=LABEL, fontweight="bold", va="baseline")
    N["examples"] = []
    for i, (clip, why) in enumerate(picks):
        lm = lms[clip]
        truth = truth_of(clip)
        top_of_row = total - head - i * (row + between)
        fig.add_artist(Line2D([edge / WIDTH, 1 - edge / WIDTH], [(top_of_row + 0.1) / total] * 2, color=GRID, linewidth=0.8))
        fig.text(edge / WIDTH, top_of_row / total, short(table[classes[truth]]["english"]), fontsize=LABEL, fontweight="bold", va="top")
        fig.text(edge / WIDTH, (top_of_row - 0.16) / total, f"Signer {row_of[clip]['signer_id'] + 1}\n" + textwrap.fill(why, 24), color=MUTED, va="top", linespacing=1.25)
        box = None
        for j, frac in enumerate((0.35, 0.65)):
            ax = place(edge + j * left / 2, top_of_row - row, left / 2 - 0.05, row - 0.6)
            ax.set_anchor("S")
            box, _ = draw_skeleton(ax, lm, int(frac * (len(lm["kpts"]) - 1)), box, lw=0.9)
        entry = {"clip_case": why, "shown": table[classes[truth]]["english"], "signer": f"Signer {row_of[clip]['signer_id'] + 1}", "answers": {}}
        for j, (name, _) in enumerate(show):
            ax = place(edge + left + gap + j * pitch, top_of_row - row, pitch - 0.05, row)
            p = by_clip[clip][name][0]
            top = np.argsort(-p)[:3]
            colors = [COLORS[PROPOSED] if t == truth else (CONTRAST if k == 0 else PLAIN) for k, t in enumerate(top)]
            ax.barh(np.arange(3) + 0.2, 100 * p[top], color=colors, height=0.32, zorder=2)
            for k, t in enumerate(top):
                weight = "bold" if t == truth else "normal"
                ax.annotate(short(table[classes[t]]["english"]), (0, k - 0.04), xytext=(3, 0), textcoords="offset points", va="bottom", ha="left", fontweight=weight)
                ax.text(100 * p[t] + 3, k + 0.2, f"{100 * p[t]:.0f}%", va="center_baseline", ha="left", fontweight=weight)
            ax.set_ylim(2.5, -0.5)
            ax.set_xlim(0, 134)
            ax.set_yticks([])
            ax.set_xticks([0, 50, 100])
            ax.spines["bottom"].set_bounds(0, 100)
            ax.spines["bottom"].set_visible(i == len(picks) - 1)
            ax.tick_params(axis="x", length=2.5 if i == len(picks) - 1 else 0, labelbottom=i == len(picks) - 1)
            entry["answers"][name] = [{"sign": table[classes[t]]["english"], "p": float(p[t])} for t in top]
        N["examples"].append(entry)
    panels_left = (edge + left + gap) / WIDTH
    fig.text(panels_left, (foot - 0.22) / total, "Probability of the three most probable signs (%)", fontsize=LABEL, va="top")
    fig.legend(handles=[Patch(color=COLORS[PROPOSED], label="the sign shown (name in bold)"), Patch(color=CONTRAST, label="wrong first answer"),
                        Patch(color=PLAIN, label="another sign")],
               loc="lower left", bbox_to_anchor=(panels_left, 0.05 / total), ncol=3, borderaxespad=0, handlelength=1.0, handleheight=0.9)
    fig.legend(handles=hand_handles(), loc="lower left", bbox_to_anchor=(edge / WIDTH, 0.05 / total), ncol=1, borderaxespad=0)
    save(fig, out, "fig_examples")


def fig_shortcuts(out, m):
    import shortcut_baselines as sb
    spec, _, rows, classes, table = ethsl()
    label = {c: i for i, c in enumerate(classes)}
    landmarks = data.load_landmarks(rows, spec.features / "mediapipe_holistic")
    feats = {r["clip_id"]: sb.recording_features(r, landmarks[r["clip_id"]]) for r in rows}
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    floor, within, sessions = {}, [], summarize.class_sessions(classes)
    feature_sets = dict(sb.FEATURE_SETS)
    feature_sets["backdrop, camera placement and body visibility"] = ["backdrop", "camera", "visibility"]   # none of these depends on the sign
    for name, groups in feature_sets.items():
        per_signer = []
        for fold in folds.nested_loso(spec.main_signers):
            train, test = folds.select(rows, fold["dev"]), folds.select(rows, [fold["test"]])
            xy = lambda part: (np.array([np.concatenate([feats[r["clip_id"]][g] for g in groups]) for r in part], float),   # noqa: E731
                               np.array([label[r["class_idx"]] for r in part]))
            (xtr, ytr), (xte, yte) = xy(train), xy(test)
            scaler = StandardScaler().fit(xtr)
            clf = LogisticRegression(max_iter=5000).fit(scaler.transform(xtr), ytr)
            per_signer.append(float((clf.predict(scaler.transform(xte)) == yte).mean()))
            if name == "all of the above":
                within.append(summarize.within_session(clf.predict_log_proba(scaler.transform(xte)), yte, sessions)[0])
        floor[name] = float(np.mean(per_signer))

    def inner(name):                       # accuracy on validation signers inside the training set, never a test signer
        import inner_report
        run = inner_report.load(name, TAG)
        if not run:
            return None
        per_fold = collections.defaultdict(list)
        for (fold, _), d in run.items():
            per_fold[fold].append((d["logp"].argmax(1) == d["y"]).mean())
        return float(np.mean([np.mean(v) for v in per_fold.values()]))

    def autsl(name):
        loaded = summarize_fewsigner.load(name)
        if loaded is None:
            return None
        runs_ = loaded[0]
        return float(np.mean([np.mean([r["unseen"] for r in runs_[d].values()]) for d in runs_]))

    def autsl_thirteen(name, repeats=200):
        """The 100-sign probe of the benchmark asked a 13-sign question: clips and answers limited to
        13 signs drawn at random, so that its accuracy can be set beside the 13 signs studied here."""
        rng = np.random.default_rng(0)
        files = sorted((paths.RUNS / name / "autsl-fs").glob("*/seed*/draw*/test_preds.npz"))
        if not files:
            return None
        values = []
        for f in files:
            z = np.load(f)
            logits, y = z["logits"], z["y"]
            for _ in range(repeats // len(files) + 1):
                keep = rng.choice(logits.shape[1], size=13, replace=False)
                rows_ = np.isin(y, keep)
                pred = keep[logits[rows_][:, keep].argmax(axis=1)]
                values.append(float((pred == y[rows_]).mean()))
        return float(np.mean(values))

    probes = {"head_and_shoulders_only": inner("probe_kp_head_shoulders"), "head_motion_only_variant": inner("probe_kp_head_motion"),
              "face_crop_only": inner("probe_crop_face_only"), "keypoints_without_hands": inner("ablate_kp_no_hands"),
              "hand_crops_only": inner("ablate_crop_hands_only"), "full_keypoints_from_scratch": inner("kp_transformer_rtmw"),
              "full_keypoints_from_scratch_mirroring": inner("kp_transformer_rtmw_flip"),
              "full_keypoints_pretrained": inner("kp_s_hm_wlasl_aslc_autsl")}
    N["shortcuts"] = {"chance": 1 / len(classes), "recording_properties_only": floor, "inner_validation": probes,
                      "recording_properties_within_session": float(np.nanmean(within)),
                      "autsl_100_class_head_and_shoulders_only": autsl("probe_kp_head_shoulders"),
                      "autsl_100_class_without_hands": autsl("ablate_kp_no_hands"), "autsl_chance": 0.01,
                      "autsl_head_and_shoulders_only_13_signs_at_a_time": autsl_thirteen("probe_kp_head_shoulders")}
    draw_shortcuts(out, 1 / len(classes), floor["all of the above"], probes)


def draw_shortcuts(out, chance, recording, probes):
    bars = [("Guessing", chance, CHANCE, False),          # label, accuracy, colour, whether the input has no keypoints of arms or hands
            ("Recording properties only\n(scored on held-out signers)", recording, CONTRAST, True),
            ("Head and shoulders only", probes["head_and_shoulders_only"], CONTRAST, True),
            ("Face crop only", probes["face_crop_only"], CONTRAST, True),
            ("Keypoints without hands", probes["keypoints_without_hands"], CONTRAST, False),
            (TWO_LINES[SCRATCH], probes["full_keypoints_from_scratch"], COLORS[SCRATCH], False),
            (TWO_LINES[PROPOSED], probes["full_keypoints_pretrained"], COLORS[PROPOSED], False)]
    bars = [b for b in bars if b[1] is not None]
    fig, ax = panels(1, 1, 3.75, NARROW)
    ax.barh(range(len(bars)), [100 * b[1] for b in bars], color=[b[2] for b in bars], height=0.62, zorder=2)
    for i, b in enumerate(bars):
        ax.text(100 * b[1] + 1.5, i, f"{100 * b[1]:.1f}", va="center_baseline", bbox=BACK)
    grouped = [i for i, b in enumerate(bars) if b[3]]
    if grouped:
        x, lo, hi = 84, min(grouped) - 0.31, max(grouped) + 0.31
        ax.plot([x - 1.5, x, x, x - 1.5], [lo, lo, hi, hi], color=MUTED, linewidth=0.8, solid_capstyle="butt")
        ax.text(x + 2, (lo + hi) / 2, "no keypoints\nof arms\nor hands", color=MUTED, va="center", linespacing=1.25, bbox=BACK)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    bar_grid(ax, "x")
    ax.set_xlabel("Top-1 accuracy on signers not trained on (%)")
    note(ax, "Recording properties: clip length, backdrop, camera placement, body visibility and how\n"
         "often each hand is found, given to a logistic regression. The second to fifth bars (orange)\n"
         "leave out part or all of the sign; the two bars at the bottom use all keypoints. The second\n"
         "bar is scored on held-out signers, the bars below it on validation signers in the training folds.")
    save(fig, out, "fig_shortcuts")


# ---- the public benchmark ---------------------------------------------------------------------
LADDER = [("conv_bigru_tuned", "Conv2D+BiGRU, tuned\n(MediaPipe landmarks)", COLORS["conv_bigru_tuned"]),          # the colour says how the model was trained
          ("kp_transformer_mediapipe", "Keypoint transformer\n(MediaPipe landmarks)", COLORS[SCRATCH]),
          ("kp_transformer_rtmw", "Keypoint transformer\n(RTMW keypoints)", COLORS[SCRATCH]),
          ("kp_transformer_rtmw_flip", "+ mirrored clips in training", COLORS[SCRATCH]),
          ("kp_transformer_rtmw_hm", "+ head as movement", COLORS[SCRATCH]),
          ("kp_s_hm_wlasl", "+ pretraining on WLASL", COLORS[PROPOSED]),
          ("kp_s_hm_wlasl_aslc", "+ pretraining on ASL Citizen\n(proposed)", COLORS[PROPOSED]),
          ("kp_m_hm_wlasl_aslc", "Proposed, with a\nlarger encoder", COLORS[PROPOSED])]


def fig_fewsigner(out):
    loaded = {name: summarize_fewsigner.load(name) for name, _, _ in LADDER + [("crop_transformer_dino", "", "")]}
    N["fewsigner"] = {}
    fig, axes = panels(1, 2, 4.0, gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    labels, k = [], 0
    for name, label, color in LADDER:
        if loaded[name] is None:
            continue
        runs_ = loaded[name][0]
        per_draw = np.array([np.mean([r["unseen"] for r in runs_[d].values()]) for d in sorted(runs_)])
        mirrored = np.array([np.mean([r["mirrored"] for r in runs_[d].values()]) for d in sorted(runs_)])
        inner = np.array([np.mean([r["inner"] for r in runs_[d].values()]) for d in sorted(runs_)])
        ax.barh(k, 100 * per_draw.mean(), color=color, height=0.66, zorder=2)
        ax.scatter(100 * per_draw, np.full(len(per_draw), k) + np.linspace(-0.2, 0.2, len(per_draw)), s=9, color="white", edgecolor=INK, linewidth=0.5, zorder=3)
        ax.text(100 * per_draw.max() + 2.5, k, f"{100 * per_draw.mean():.1f}", va="center_baseline", bbox=BACK)
        labels.append(label)
        N["fewsigner"][name] = {"draws": len(per_draw), "unseen": float(per_draw.mean()), "sd_over_draws": float(per_draw.std(ddof=1)),
                                "min": float(per_draw.min()), "max": float(per_draw.max()), "inner_validation": float(inner.mean()),
                                "mirrored_test": None if np.isnan(mirrored).all() else float(np.nanmean(mirrored)),
                                "per_draw": [float(v) for v in per_draw]}
        k += 1
    if loaded["crop_transformer_dino"] is not None:
        runs_ = loaded["crop_transformer_dino"][0]
        per_draw = np.array([np.mean([r["unseen"] for r in runs_[d].values()]) for d in sorted(runs_)])
        N["fewsigner"]["crop_transformer_dino"] = {"draws": len(per_draw), "unseen": float(per_draw.mean()), "min": float(per_draw.min()), "max": float(per_draw.max())}
    ax.set_yticks(range(len(labels)), labels)
    for tick in ax.get_yticklabels():          # three rows have the colour of pretraining; the proposed one of them is set in bold
        tick.set_fontweight("bold" if "(proposed)" in tick.get_text() else "normal")
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(0, 104)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    bar_grid(ax, "x")
    ax.set_xlabel("Top-1 accuracy on unseen signers (%)")
    ax.set_title("(a) Accuracy as the recogniser is built up")
    legend_below(ax, [Patch(color=COLORS["conv_bigru_tuned"], label="Conv2D+BiGRU, tuned"), Patch(color=COLORS[SCRATCH], label="Keypoint transformer, from scratch"),
                      Patch(color=COLORS[PROPOSED], label="Keypoint transformer, pretrained"),
                      Line2D([], [], linestyle="none", marker="o", markersize=3.4, color="white", markeredgecolor=INK, markeredgewidth=0.5,
                             label="one draw of four training signers")], ncol=2, handlelength=1.0, handleheight=0.9)
    ax = axes[1]
    rows_ = [n for n, _, _ in LADDER if n in N["fewsigner"]]
    tint = {n: color for n, _, color in LADDER}
    for k, n in enumerate(rows_):
        as_recorded, mirrored = N["fewsigner"][n]["unseen"], N["fewsigner"][n]["mirrored_test"]
        if mirrored is None:
            ax.text(2, k, "not tested on mirrored clips", color=MUTED, va="center_baseline", bbox=BACK)
            continue
        ax.barh([k - 0.17, k + 0.17], [100 * as_recorded, 100 * mirrored], color=[tint[n], CONTRAST], height=0.3, zorder=2)
        ax.text(100 * as_recorded + 2.5, k - 0.17, f"{100 * as_recorded:.1f}", va="center_baseline", bbox=BACK)
        ax.text(100 * mirrored + 2.5, k + 0.17, f"{100 * mirrored:.1f}", va="center_baseline", bbox=BACK)
    ax.set_yticks([])
    ax.set_ylim(len(rows_) - 0.5, -0.5)
    ax.set_xlim(0, 104)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    bar_grid(ax, "x")
    ax.set_xlabel("Top-1 accuracy on unseen signers (%)")
    ax.set_title("(b) Test clips mirrored")
    legend_below(ax, [(Patch(color=COLORS[SCRATCH]), Patch(color=COLORS[PROPOSED])), Patch(color=CONTRAST)],
                 labels=["upper bar: clips as recorded", "lower bar: clips mirrored left to right"],
                 handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)}, handlelength=1.6, handleheight=0.9)
    footnote(fig, "Public benchmark AUTSL: 100 signs, four training signers, 33 unseen signers. A row marked + adds one change to the row above it.\n"
             "MediaPipe and RTMW are pose estimators; WLASL and ASL Citizen are datasets of American Sign Language.")
    save(fig, out, "fig_fewsigner")
    std = {}
    for name in ("kp_s_hm_wlasl_aslc", "kp_transformer_rtmw_hm"):
        for f in (paths.RUNS / name / "autsl-standard").glob("*/seed*/result.json"):
            r = json.loads(f.read_text())
            std[name] = {"val_top1": r["val_top1"], "test_top1": r["test_top1"], "epochs": r["selected_epochs"],
                         "test_per_signer_min": min(r["test_top1_per_signer"].values()), "test_signers": len(r["test_top1_per_signer"])}
    N["autsl_standard"] = std
    N["pretraining"] = {}
    for f in sorted((paths.ROOT / "external" / "pretrained").glob("*.json")):
        d = json.loads(f.read_text())
        N["pretraining"][f.stem] = {"classes": d["classes"], "training_clips": d["training_clips"], "wlasl_test_top1": d["wlasl_test_top1"]}


def fig_signers(out):
    found = sorted((paths.RUNS / "kp_s_hm_wlasl_aslc" / "autsl-signers").glob("*/seed*/k*_holdout*/result.json"))
    code = {p: json.loads((p.parents[1] / "identity.json").read_text())["code"] for p in found}
    newest = code[max(found, key=lambda p: p.stat().st_mtime)]
    results = [json.loads(p.read_text()) for p in found if code[p] == newest]
    groups = collections.defaultdict(list)
    for r in results:
        if r["trained"]:
            groups[(r["signers"], r["clips_per_signer"])].append(r)
    N["signer_count"] = {}
    for (k, c), rs in sorted(groups.items()):
        t = [r["thresholds"]["0.9"] for r in rs]
        N["signer_count"][f"{k}x{c}"] = {
            "runs": len(rs), "top1": float(np.mean([r["known_top1"] for r in rs])), "top1_min": float(min(r["known_top1"] for r in rs)),
            "top1_max": float(max(r["known_top1"] for r in rs)), "auroc": float(np.mean([r["auroc"] for r in rs])),
            "auroc_min": float(min(r["auroc"] for r in rs)), "auroc_max": float(max(r["auroc"] for r in rs)),
            "known_accepted": float(np.mean([x["known_accepted"] for x in t])), "withheld_declined": float(np.mean([x["withheld_declined"] for x in t])),
            "training_clips": rs[0]["training_clips"], "test_signers": rs[0]["test_signers"]}
    fig, axes = panels(1, 2, 3.75)
    each = {"color": COLORS[PROPOSED], "marker": "o", "markersize": 3.4}          # the two series often coincide: an open square with the dot inside it shows both
    shared = {"color": CONTRAST, "linestyle": (0, (4, 2)), "marker": "s", "markersize": 6, "markerfacecolor": "white", "markeredgecolor": CONTRAST, "markeredgewidth": 1.0}
    for ax, key, ylabel, title in ((axes[0], "top1", "Top-1 accuracy on 30 unseen signers (%)", "(a) Recognising known signs"),
                                   (axes[1], "auroc", "Area under the ROC curve", "(b) Telling known from withheld signs")):
        scale = 100 if key == "top1" else 1
        fixed = [(k, N["signer_count"][f"{k}x6"]) for k in (2, 3, 4, 6, 7) if f"{k}x6" in N["signer_count"]]
        band = ax.fill_between([k for k, _ in fixed], [scale * v[key + "_min"] for _, v in fixed], [scale * v[key + "_max"] for _, v in fixed],
                               color=COLORS[PROPOSED], alpha=0.16, linewidth=0, label="lowest and highest of the\nchoices of signers")
        ax.plot([k for k, _ in fixed], [scale * v[key] for _, v in fixed], zorder=2, **{**each, "marker": "none"})
        budget = [(k, N["signer_count"][f"{k}x{c}"]) for k, c in ((2, 6), (3, 4), (4, 3), (6, 2)) if f"{k}x{c}" in N["signer_count"]]
        ax.plot([k for k, _ in budget], [scale * v[key] for _, v in budget], zorder=3, **shared)
        ax.plot([k for k, _ in fixed], [scale * v[key] for _, v in fixed], zorder=4, **{**each, "linestyle": "none"})
        ax.grid(axis="y")
        ax.set_xlabel("Training signers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks([2, 3, 4, 5, 6, 7])
        ax.set_xlim(1.7, 7.3)
    axes[0].set_ylim(70, 90)
    axes[0].set_yticks([70, 75, 80, 85, 90])
    axes[0].legend(handles=[Line2D([], [], label="6 clips per sign from each signer", **each), band,
                            Line2D([], [], label="12 clips per sign in total, shared\namong the signers", **shared)], loc="lower right", borderaxespad=0.8, **OPAQUE)
    axes[1].set_ylim(0.5, 1.0)
    axes[1].set_yticks([0.5, 0.75, 1.0], ["0.50\n(chance)", "0.75", "1.00"])
    axes[1].text(0.97, 0.05, "Series as in (a).", transform=axes[1].transAxes, ha="right", va="bottom", color=MUTED, bbox=BACK)
    note(axes[0], "Proposed model on the public benchmark AUTSL. Points:\nmean of seven choices of the training signers; all seven\n"
         "can be chosen in one way only, so the band closes there.\nThe accuracy axis starts at 70%.")
    note(axes[1], "Withheld signs: a tenth of the 100 signs, left out of\ntraining and to be declined when shown; they are told\nfrom known signs by the highest class probability.")
    save(fig, out, "fig_signers")


def fig_openset(out):
    found = sorted((paths.RUNS / "kp_s_hm_wlasl_aslc" / "autsl-openset").glob("*/seed*/draw*_holdout*/result.json"))
    code = {p: json.loads((p.parents[1] / "identity.json").read_text())["code"] for p in found}
    newest = code[max(found, key=lambda p: p.stat().st_mtime)]
    found = [p for p in found if code[p] == newest and (p.parent / "outputs.npz").exists()]
    results = [json.loads(p.read_text()) for p in found]
    grid = np.linspace(0, 1, 201)
    rocs = {"highest probability": [], "log-sum of logits (energy)": []}
    aurocs = {s: [] for s in ro.SCORES}
    for p in found:
        z = np.load(p.parent / "outputs.npz")
        n, n_k = int(z["n_known"]), len(z["known_y"])
        logits = np.concatenate([z["known_logits"], z["withheld_logits"]])
        feats = np.concatenate([z["known_feats"], z["withheld_feats"]])
        full = ro.familiarity(logits, feats, z["ref_feats"], z["ref_y"], n)
        for s in ro.SCORES:
            known, withheld = full[s][:n_k], full[s][n_k:]
            aurocs[s].append(ro.auroc(known, withheld))
            if s in rocs:
                thr = np.quantile(withheld, 1 - grid)                  # share of withheld clips wrongly accepted
                rocs[s].append([(known >= t).mean() for t in thr])
    N["openset"] = {
        "runs": len(found), "draws": len({r["draw"] for r in results}), "withheld_sets": sorted({r["holdout"] for r in results}),
        "known_top1": float(np.mean([r["known_top1"] for r in results])),
        "auroc": {s: {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v)),
                      "runs_above_highest_probability": int(sum(a > b for a, b in zip(v, aurocs[ro.SCORES[0]])))} for s, v in aurocs.items()},
        "thresholds": {share: {k: float(np.nanmean([r["thresholds"][share][k] for r in results])) for k in ("known_accepted", "accuracy_on_accepted", "withheld_declined")}
                       for share in ("0.95", "0.9", "0.8")},
        "known_clips_mean": float(np.mean([r["known_clips"] for r in results])), "withheld_clips_mean": float(np.mean([r["withheld_clips"] for r in results]))}
    mine = {(r["draw"], r["holdout"]): r for r in results}
    for name, tag in (("kp_transformer_rtmw_hm", "from_scratch"), ("kp_s_hm_wlasl_aslc_oe", "outlier_exposure")):
        fs = sorted((paths.RUNS / name / "autsl-openset").glob("*/seed*/draw*_holdout*/result.json"))
        if fs:
            rs = [json.loads(p.read_text()) for p in fs]
            same = [mine[(r["draw"], r["holdout"])] for r in rs if (r["draw"], r["holdout"]) in mine]
            N["openset"][tag] = {"runs": len(rs), "auroc": float(np.mean([r["auroc"] for r in rs])), "known_top1": float(np.mean([r["known_top1"] for r in rs])),
                                 "proposed_on_the_same_runs": {"runs": len(same), "auroc": float(np.mean([r["auroc"] for r in same])),
                                                               "known_top1": float(np.mean([r["known_top1"] for r in same]))}}
    signer_means = []
    for p in found:
        z = np.load(p.parent / "outputs.npz")
        ok = z["known_logits"][:, :int(z["n_known"])].argmax(axis=1) == z["known_y"]
        signer_means.append(np.mean([ok[z["known_signer"] == s].mean() for s in np.unique(z["known_signer"])]))
    N["openset"]["known_top1_mean_over_signers"] = float(np.mean(signer_means))
    draw_openset(out, grid, rocs, aurocs, N["openset"]["thresholds"], len(found))


def draw_openset(out, grid, rocs, aurocs, t, n_runs):
    energy = "log-sum of logits (energy)"
    tint = {ro.SCORES[0]: COLORS[PROPOSED]}          # the score the recogniser uses; every other score is plain
    fig, axes = panels(1, 3, 3.75, gridspec_kw={"width_ratios": [1.2, 0.8, 0.85]})
    ax = axes[0]
    ax.plot([0, 100], [0, 100], color=CHANCE, linestyle=(0, (4, 2)), linewidth=0.9, label="chance")
    r = np.array(rocs[ro.SCORES[0]])
    band = ax.fill_between(100 * grid, 100 * r.min(axis=0), 100 * r.max(axis=0), color=COLORS[PROPOSED], alpha=0.16, linewidth=0)
    line, = ax.plot(100 * grid, 100 * r.mean(axis=0), color=COLORS[PROPOSED], clip_on=False)
    dotted = {"color": INK, "linewidth": 1.0, "linestyle": (0, (1.5, 1.5))}          # energy gives nearly the same curve: dotted and on top, so that both show
    ax.plot(100 * grid, 100 * np.array(rocs[energy]).mean(axis=0), clip_on=False, label="energy", **dotted)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_box_aspect(1)
    ax.set_anchor("N")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.set_xlabel("Withheld signs accepted (%)")
    ax.set_ylabel("Known signs accepted (%)")
    ax.set_title("(a) ROC curves")
    handles = ax.get_legend_handles_labels()[0]
    legend_below(ax, [(band, line), handles[1], handles[0]], labels=["highest probability", "energy", "chance"], handler_map={tuple: HandlerTuple(ndivide=1)})
    note(ax, f"Lines: mean of {n_runs} runs.\nBand: lowest and highest run\nof the highest probability.", -72)
    ax = axes[1]
    names = {"highest probability": "Highest probability\n(used by the recogniser)", "highest logit": "Highest logit", "log-sum of logits (energy)": "Energy\n(log-sum of logits)",
             "cosine to nearest class centre": "Cosine to nearest\nclass centre", ro.SCORES[4]: "Distance to 5th nearest\ntraining clip",
             "Mahalanobis distance to nearest class": "Mahalanobis distance\nto nearest class",
             "Mahalanobis, relative to the whole training set": "Mahalanobis, relative to\nthe whole training set"}
    means = [np.mean(aurocs[s]) for s in ro.SCORES]
    ax.barh(range(len(ro.SCORES)), [m_ - 0.5 for m_ in means], left=0.5, color=[tint.get(s, PLAIN) for s in ro.SCORES], height=0.62, zorder=2)
    ax.errorbar(means, range(len(ro.SCORES)), xerr=[[m_ - min(aurocs[s]) for m_, s in zip(means, ro.SCORES)], [max(aurocs[s]) - m_ for m_, s in zip(means, ro.SCORES)]],
                fmt="none", color=INK, linewidth=0.8, capsize=2, capthick=0.8, zorder=3)
    for i, (m_, s) in enumerate(zip(means, ro.SCORES)):
        ax.text(max(aurocs[s]) + 0.022, i, f"{m_:.3f}", va="center_baseline", bbox=BACK)
    ax.set_yticks(range(len(ro.SCORES)), [names[s] for s in ro.SCORES])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.07)
    ax.set_xticks([0.5, 0.75, 1.0], ["0.50\n(chance)", "0.75", "1.00"])
    ax.spines["bottom"].set_bounds(0.5, 1.0)
    bar_grid(ax, "x")
    ax.set_xlabel("Area under the ROC curve", loc="right")
    ax.set_title("(b) Seven familiarity scores")
    note(ax, f"Bars: mean of {n_runs} runs.\nWhiskers: lowest and highest run.", -44)
    ax = axes[2]
    shares = ("0.95", "0.9", "0.8")
    y = np.arange(3)
    for k, (key, color, label) in enumerate((("known_accepted", PLAIN, "known signs accepted"), ("accuracy_on_accepted", COLORS[PROPOSED], "correct among the accepted"),
                                             ("withheld_declined", CONTRAST, "withheld signs declined"))):
        values = [100 * t[s][key] for s in shares]
        ax.barh(y + (k - 1) * 0.27, values, 0.24, color=color, label=label, zorder=2)
        for y_, v in zip(y, values):
            ax.text(v + 2.5, y_ + (k - 1) * 0.27, f"{v:.0f}", va="center_baseline", bbox=BACK)
    ax.set_yticks(y, ["95%", "90%", "80%"])
    ax.invert_yaxis()
    bar_grid(ax, "x")
    ax.set_ylabel("Share of the training signers' clips\nthat the threshold accepts")
    ax.set_xlabel("Clips (%)")
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_title("(c) Three thresholds")
    legend_below(ax, None, handlelength=1.0, handleheight=0.9)
    footnote(fig, "Public benchmark AUTSL: 90 signs are trained from four signers and 10 are withheld; all clips scored are of unseen signers.\n"
             "The thresholds of (c) are on the highest probability and are set on the clips of the training signers.")
    save(fig, out, "fig_openset")


def runtime():
    """Time per clip on the processors of this machine, without a graphics card."""
    import torch

    from ethsl import models, train
    spec, _, rows, classes, _ = ethsl()
    threads = torch.get_num_threads()
    sample = sorted(rows, key=lambda r: r["clip_id"])[::40][:12]
    N["runtime"] = {"threads": threads, "clips_timed": len(sample), "models": {}}
    serving = paths.ROOT / "serving"
    for name, label, _ in MODELS:
        meta_file = serving / name / TAG / "seed0" / "fold0.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text())
        cfg = meta["config"]
        net = models.build(cfg["model"], len(classes), **cfg["model_args"])
        net.load_state_dict(torch.load(meta_file.with_suffix(".pt"), map_location="cpu", weights_only=True))
        net.eval()
        source = cfg["source"] if isinstance(cfg["source"], str) else cfg["source"][0]
        landmarks = data.load_landmarks(sample, spec.features / source)
        train.predict_rows(net, cfg, sample[:1], landmarks)
        took = []
        for r in sample * 3:
            t0 = time.perf_counter()
            train.predict_rows(net, cfg, [r], landmarks)
            took.append(1000 * (time.perf_counter() - t0))
        N["runtime"]["models"][name] = {"ms_per_clip_median": float(np.median(took)), "parameters": int(sum(p.numel() for p in net.parameters()))}
    try:
        import extract_rtmw as ex
        from rtmlib import RTMPose, YOLOX
        detector = YOLOX(ex.MODELS["det"], model_input_size=ex.MODELS["det_input_size"], backend="onnxruntime", device="cpu")
        pose = RTMPose(ex.MODELS["pose"], model_input_size=ex.MODELS["pose_input_size"], backend="onnxruntime", device="cpu")
        ex.limit_threads(detector, ex.MODELS["det"], threads)
        ex.limit_threads(pose, ex.MODELS["pose"], threads)
        per_frame = []
        for r in sample[:4]:
            t0 = time.perf_counter()
            got = ex.extract(spec.video_root / r["rel_path"], detector, pose)
            per_frame.append((time.perf_counter() - t0) / len(got["kpts"]))
        N["runtime"]["rtmw_seconds_per_frame"] = float(np.median(per_frame))
        N["runtime"]["rtmw_seconds_per_median_clip"] = float(np.median(per_frame) * np.median([r["n_frames"] for r in rows]))
    except Exception as e:                    # the extractor needs its model files; the rest of the numbers do not
        N["runtime"]["rtmw_error"] = f"{type(e).__name__}: {e}"
    mp_python = __import__("os").environ.get("ETHSL_MP_PYTHON")
    if mp_python:
        code = ("import sys, time; sys.path.insert(0, sys.argv[1]); import extract_mediapipe as e; t = time.perf_counter(); "
                "a = e.extract(sys.argv[2], 1); print((time.perf_counter() - t) / len(a['pose']))")
        took = []
        for r in sample[:4]:
            done = subprocess.run([mp_python, "-c", code, str(Path(__file__).resolve().parent), str(spec.video_root / r["rel_path"])],
                                  capture_output=True, text=True, timeout=600)
            if done.returncode == 0:
                took.append(float(done.stdout.strip().splitlines()[-1]))
        if took:
            N["runtime"]["mediapipe_seconds_per_frame"] = float(np.median(took))


def extra_numbers(runs):
    """Numbers quoted in the text that belong to no figure."""
    import inner_report
    spec, _, rows, classes, table = ethsl()
    sessions = summarize.class_sessions(classes)

    def newest_results(name):
        base = paths.RUNS / name / TAG
        ids = [p for p in base.glob("*") if any(p.glob("seed*/outer*/result.json"))]
        if not ids:
            return []
        run = max(ids, key=lambda p: max(f.stat().st_mtime for f in p.glob("seed*/outer*/result.json")))
        return [json.loads(f.read_text()) for f in sorted(run.glob("seed*/outer*/result.json"))]

    # accuracy on validation signers (inner folds), overall and when a given signer is the validation signer
    val = {}
    for name in ("kp_transformer_mediapipe", "kp_transformer_rtmw", "kp_transformer_rtmw_flip", "kp_transformer_rtmw_hm", "kp_s_hm_wlasl_aslc",
                 "kp_s_hm_wlasl_aslc_autsl", "conv_bigru_tuned", "conv_bigru_as_described", "crop_transformer_dino", "ablate_crop_hands_only"):
        res = newest_results(name)
        if not res:
            continue
        per_signer = collections.defaultdict(list)
        for r in res:
            for s, v in r["inner_val_acc_per_signer"].items():
                per_signer[int(s)].append(v)
        val[name] = {"mean": float(np.mean([r["inner_val_acc"] for r in res])), "folds": len(res), "seeds": len({r["seed"] for r in res}),
                     "as_validation_signer": {f"Signer {s + 1}": float(np.mean(v)) for s, v in sorted(per_signer.items())}}
    N["ethsl_validation"] = val

    # the from-scratch transformer was run twice (the code changed in between); the pose estimator was chosen on the first run
    by_run = {}
    for run in sorted((paths.RUNS / "kp_transformer_rtmw" / TAG).glob("*")):
        res = [json.loads(f.read_text()) for f in sorted(run.glob("seed*/outer*/result.json"))]
        if len(res) == 15:
            fourth = [v for r in res for s, v in r["inner_val_acc_per_signer"].items() if int(s) == spec.main_signers[3]]
            by_run[run.name] = {"mean": float(np.mean([r["inner_val_acc"] for r in res])), "signer_4_as_validation_signer": float(np.mean(fourth))}
    N["ethsl_validation_by_run"] = {"kp_transformer_rtmw": by_run}

    # where the wrong answers go: to a sign of another type, to a sign of another session
    kinds = [table[c]["type"] for c in classes]
    N["error_locality"] = {}
    for name in ("kp_s_hm_wlasl_aslc_autsl", "kp_transformer_rtmw", "conv_bigru_tuned", "conv_bigru_as_described"):
        answers = errors = other_type = other_session = 0
        for per_signer in runs[name]["seeds"].values():
            for d in per_signer.values():
                pred, y = d["logits"].argmax(1), d["y"]
                wrong = pred != y
                answers += len(y)
                errors += int(wrong.sum())
                other_type += sum(kinds[a] != kinds[b] for a, b in zip(pred[wrong], y[wrong]))
                other_session += sum(sessions[a] != sessions[b] for a, b in zip(pred[wrong], y[wrong]))
        N["error_locality"][name] = {"answers": answers, "errors": errors, "to_another_sign_type": int(other_type), "to_another_session": int(other_session)}
    N["sessions_by_sign"] = {table[c]["english"]: int(s) for c, s in zip(classes, sessions)}

    # the same held-out clips mirrored left to right
    N["ethsl_mirrored_test"] = {}
    for name in ("kp_s_hm_wlasl_aslc_autsl", "kp_transformer_rtmw"):
        per_signer = collections.defaultdict(list)
        for r in runs[name]["results"]:
            if "test_top1_mirrored" in r:
                per_signer[r["test_signers"][0]].append(r["test_top1_mirrored"])
        if per_signer:
            N["ethsl_mirrored_test"][name] = float(np.mean([np.mean(v) for v in per_signer.values()]))

    # referral with a threshold fixed beforehand on the training signers' out-of-fold clips
    N["referral_fixed_threshold"] = {}
    for name in ("kp_s_hm_wlasl_aslc_autsl", "kp_transformer_rtmw"):
        base = paths.RUNS / name / TAG / runs[name]["id"]
        answered, right, per_fold = [], [], []
        for f in sorted(base.glob("seed*/outer*/inner_preds.npz")):
            if not (f.parent / "test_preds.npz").exists():
                continue
            inner, test = np.load(f), np.load(f.parent / "test_preds.npz")
            thr = np.quantile(softmax(inner["logits"]).max(axis=1), 0.10)
            p = softmax(test["logits"])
            keep = p.max(axis=1) >= thr
            answered.append(keep.mean())
            right.append((p.argmax(axis=1) == test["y"])[keep].mean())
            per_fold.append(float(keep.mean()))
        N["referral_fixed_threshold"][name] = {"accepted_share_of_training_signers": 0.9, "answered": float(np.mean(answered)),
                                               "answered_min": float(min(per_fold)), "answered_max": float(max(per_fold)),
                                               "correct_among_answered": float(np.mean(right)), "folds": len(answered)}

    # what the probe and the recording properties still tell among the signs of one session
    def probe_within(name):
        run = inner_report.load(name, TAG)
        values = [summarize.within_session(d["logp"], d["y"], sessions)[0] for d in run.values()] if run else []
        return float(np.nanmean(values)) if values else None
    sizes = collections.Counter(sessions)
    N["sessions"] = {"number": len(sizes), "signs_per_session": sorted(sizes.values(), reverse=True),
                     "clips_in_sessions_of_two_or_more": int(sum(sizes[sessions[classes.index(r["class_idx"])]] >= 2 for r in rows)),
                     "head_and_shoulders_probe_within_session": probe_within("probe_kp_head_shoulders"),
                     "head_motion_probe_within_session": probe_within("probe_kp_head_motion")}

    # the benchmark: hands removed, on the draws both configurations ran; how many configurations were scored there
    a, b = summarize_fewsigner.load("ablate_kp_no_hands"), summarize_fewsigner.load("kp_transformer_rtmw_flip")
    if a and b:
        common = sorted(set(a[0]) & set(b[0]))
        N["fewsigner_without_hands"] = {"draws": len(common),
                                        "without_hands": float(np.mean([np.mean([r["unseen"] for r in a[0][d].values()]) for d in common])),
                                        "with_hands": float(np.mean([np.mean([r["unseen"] for r in b[0][d].values()]) for d in common]))}
    probe = summarize_fewsigner.load("probe_kp_head_shoulders")
    N["fewsigner_probe_draws"] = len(probe[0]) if probe else 0
    if probe:                                       # did the probe fit its own training signers on the benchmark?
        files = sorted((paths.RUNS / "probe_kp_head_shoulders" / "autsl-fs").glob("*/seed*/draw*/result.json"))
        N["fewsigner_probe_trained"] = [bool(json.loads(f.read_text())["trained"]) for f in files]

    # gain from pretraining in each draw of the benchmark
    a, b = summarize_fewsigner.load("kp_s_hm_wlasl_aslc"), summarize_fewsigner.load("kp_transformer_rtmw_hm")
    if a and b:
        gain = [np.mean([r["unseen"] for r in a[0][d].values()]) - np.mean([r["unseen"] for r in b[0][d].values()]) for d in sorted(set(a[0]) & set(b[0]))]
        N["fewsigner_pretraining_gain"] = {"draws": len(gain), "mean": float(np.mean(gain)), "min": float(min(gain)), "max": float(max(gain))}

    # the image stream fused with the keypoint stream, with the weight chosen on the training signers' out-of-fold clips
    import fuse_fewsigner as ff
    N["fewsigner_fusion"] = {}
    image = ff.load("crop_transformer_dino")
    for name in ("kp_transformer_rtmw_hm", "kp_s_hm_wlasl_aslc"):
        keypoints, scores = ff.load(name), []
        for key in sorted(set(keypoints) & set(image)):
            a, b = keypoints[key], image[key]
            if not all(np.array_equal(a[part]["clip_ids"], b[part]["clip_ids"]) for part in ("inner", "test")):
                continue
            oof = [((w * a["inner"]["logp"] + (1 - w) * b["inner"]["logp"]).argmax(1) == a["inner"]["y"]).mean() for w in ff.WEIGHTS]
            w = min((x for x, v in zip(ff.WEIGHTS, oof) if v >= max(oof) - 1e-12), key=lambda x: abs(x - 0.5))
            y, s = a["test"]["y"], a["test"]["signer_ids"]
            scores.append((ff.signer_macro(a["test"]["logp"].argmax(1), y, s), ff.signer_macro((w * a["test"]["logp"] + (1 - w) * b["test"]["logp"]).argmax(1), y, s)))
        if scores:
            alone, fused = np.array(scores).T
            N["fewsigner_fusion"][name] = {"draws": len(scores), "keypoints_alone": float(alone.mean()), "fused": float(fused.mean()),
                                           "draws_in_which_fusion_is_higher": int((fused > alone).sum())}
    N["fewsigner_configurations_scored"] = sorted(p.parent.name for p in paths.RUNS.glob("*/autsl-fs"))
    N["fewsigner_all_configurations"] = {}          # every configuration that was scored on the benchmark's unseen signers
    for name in N["fewsigner_configurations_scored"]:
        loaded = summarize_fewsigner.load(name)
        if loaded:
            per_draw = [float(np.mean([r["unseen"] for r in loaded[0][d].values()])) for d in sorted(loaded[0])]
            N["fewsigner_all_configurations"][name] = {"draws": len(per_draw), "unseen": float(np.mean(per_draw)), "min": min(per_draw), "max": max(per_draw)}

    # every evaluation on held-out signers of the Ethiopian data that was logged
    log = [json.loads(line) for line in (paths.RUNS / "outer_test_log.jsonl").read_text().splitlines() if line.strip()]
    groups = collections.defaultdict(list)
    for r in log:
        if str(r.get("dataset", "")).startswith("ethsl"):
            groups[(r["name"], r["run_id"], "repeat for saving weights" if "purpose" in r else "run")].append(r)
    N["test_log"] = [{"configuration": k[0], "run": k[1], "kind": k[2], "folds": len(v), "seeds": sorted({r["seed"] for r in v}),
                      "mean_top1": float(np.mean([r["top1"] for r in v])), "first": min(r["time"] for r in v)} for k, v in sorted(groups.items(), key=lambda kv: min(r["time"] for r in kv[1]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder that receives the figures; numbers.json is written next to it")
    ap.add_argument("--only", nargs="*", help="names of figures to draw (default: all)")
    ap.add_argument("--skip-runtime", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    want = lambda name: not args.only or name in args.only   # noqa: E731
    numbers_file = out.parent / "numbers.json"
    if numbers_file.exists():
        N.update(json.loads(numbers_file.read_text()))
    _, _, _, classes, _ = ethsl()
    runs = load_runs()
    m = {name: run_metrics(run, len(classes)) for name, run in runs.items()}
    if want("dataset"):
        fig_dataset(out)
    if want("keypoints"):
        fig_keypoints(out)
    if want("results"):
        fig_results(out, runs, m)
    if want("confusion"):
        fig_confusion(out, m)
    if want("per_class"):
        fig_per_class(out, m)
    if want("curves"):
        fig_curves(out, runs)
    if want("calibration"):
        fig_calibration(out, runs)
    if want("examples"):
        fig_examples(out, runs)
    if want("shortcuts"):
        fig_shortcuts(out, m)
    if want("fewsigner"):
        fig_fewsigner(out)
    if want("signers"):
        fig_signers(out)
    if want("openset"):
        fig_openset(out)
    if want("extra"):
        extra_numbers(runs)
    if want("runtime") and not args.skip_runtime:
        runtime()
    numbers_file.write_text(json.dumps(N, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("numbers written to", numbers_file.name)


if __name__ == "__main__":
    main()
