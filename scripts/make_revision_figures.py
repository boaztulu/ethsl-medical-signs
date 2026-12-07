"""Figures of the revised article, drawn from the stored predictions of the revision runs only.

    python scripts/make_revision_figures.py --out <figures folder> --numbers <revision_numbers.json> --submitted <numbers.json of the submission>

Uses the design of scripts/make_paper_figures.py (one palette, one type scale, print width)
and the loaders of scripts/revision_report.py. Nothing is trained here, and the drawings
contain keypoints and numbers only.
  fig_results_r1     accuracy and same-session accuracy of the seven models on held-out signers
  fig_confusion_r1   confusion matrices of three models
  fig_shortcuts_r1   accuracy with none, part or all of the sign, and accuracy by what the recording suggests
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_figures as mpf  # noqa: E402
import revision_report as rr  # noqa: E402
from summarize import class_sessions  # noqa: E402

MODELS = [   # configuration, name on two lines, colour (one family per kind of network)
    ("r1_kpt_pre_mh", "Keypoint transformer,\npretrained", "#0B5D4B"),
    ("r1_kpt_scr_mh", "Keypoint transformer,\nfrom scratch", "#58A593"),
    ("r1_spoter_mh", "SPOTER", "#9CC8BB"),
    ("r1_slgcn_mh", "SL-GCN", "#6C4F8F"),
    ("r1_hybrid_mh", "Hybrid multi-cue\n(atrous conv., BiLSTM)", "#8DB1D3"),
    ("r1_convbigru_mh", "Conv2D+BiGRU", "#2C5F8A"),
    ("r1_stackgru_mh", "Stacked GRU", "#8C9199"),
]
COLOR = {n: c for n, _, c in MODELS}
LABEL = {n: lab for n, lab, _ in MODELS}


def load_all(tag):
    runs = {}
    for name, _, _ in MODELS:
        run = rr.load_loso(name, tag)
        if run is not None:
            runs[name] = run
    return runs


def per_signer(run, fn):
    return rr.per_signer_mean(run, fn)


def fig_results(out, runs, numbers):
    _, _, _, classes, _ = mpf.ethsl()
    sessions = class_sessions(classes)
    same_fn, size = rr.same_session_fn(sessions)
    order = [n for n, _, _ in MODELS if n in runs]
    fig, axes = mpf.panels(1, 2, 3.3, gridspec_kw={"width_ratios": [1.0, 1.0]})
    for k, (ax, title, fn, chance) in enumerate((
            (axes[0], "(a) All 13 signs as candidates", lambda d: float((d["logits"].argmax(1) == d["y"]).mean()), 100 / len(classes)),
            (axes[1], "(b) Signs of the same session only", same_fn, 100 * float(np.mean(1 / size[size >= 2]))))):
        for i, name in enumerate(order):
            ps = per_signer(runs[name], fn)
            vals = np.array(list(ps.values()))
            mean, half = 100 * vals.mean(), 100 * rr.t_half(vals)
            ax.barh(i, mean, color=COLOR[name], height=0.62, zorder=2)
            ax.errorbar(mean, i, xerr=half, color=mpf.INK, capsize=2.5, linewidth=0.9, capthick=0.9, zorder=4)
            ax.scatter(100 * vals, [i] * len(vals), s=13, color="white", edgecolor=mpf.INK, linewidth=0.6, zorder=5)
            if k == 0:
                rs = (numbers["configs"].get(name) or {}).get("random_split")
                if rs:
                    ax.scatter([100 * rs["mean"]], [i + 0.31], marker="D", s=20, color=mpf.CONTRAST, edgecolor="white", linewidth=0.5, zorder=6)
            ax.text(107, i, f"{mean:.1f}", va="center_baseline", ha="left")
        ax.axvline(chance, color=mpf.CHANCE, linestyle=(0, (4, 2)), linewidth=0.9, zorder=3)
        ax.set_yticks(range(len(order)), [LABEL[n] for n in order] if k == 0 else [])
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_ylim(len(order) - 0.5, -0.5)
        mpf.bar_grid(ax, "x")
        ax.set_xlabel("Top-1 accuracy on held-out signers (%)")
        ax.set_title(title)
    mpf.legend_below(axes[0], [
        Line2D([], [], linestyle="none", marker="o", markersize=3.8, color="white", markeredgecolor=mpf.INK, markeredgewidth=0.6, label="one held-out signer"),
        Line2D([], [], color=mpf.INK, linewidth=0.9, marker="|", markersize=5, markeredgewidth=0.9, label="95% interval over the five signers"),
        Line2D([], [], linestyle="none", marker="D", markersize=4.2, color=mpf.CONTRAST, label="same model, random split of the clips"),
        Line2D([], [], color=mpf.CHANCE, linestyle=(0, (4, 2)), linewidth=0.9, label="guessing")], ncol=2)
    mpf.save(fig, out, "fig_results_r1")


def confusion(run, n):
    c = np.zeros((n, n))
    for per in run["seeds"].values():
        for d in per.values():
            np.add.at(c, (d["y"], d["logits"].argmax(1)), 1)
    return c


def fig_confusion(out, runs, show):
    _, _, _, classes, table = mpf.ethsl()
    fig, axes = mpf.panels(2, 2, 6.35)
    for ax, (name, title) in zip(axes.flat, show):
        c = confusion(runs[name], len(classes))
        share = c / c.sum(axis=1, keepdims=True)
        mpf.heat(ax, share, 0, 1, lambda v: f"{100 * v:.0f}" if v >= 0.03 else "", fontsize=mpf.CELL, lines=mpf.GRID)
        ax.set_xticks(range(len(classes)), range(1, len(classes) + 1))
        ax.set_yticks(range(len(classes)), range(1, len(classes) + 1))
        ax.set_title(title)
        ax.set_xlabel("Answer of the model (sign number)")
        ax.set_ylabel("Sign shown (sign number)")
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    depth = len(classes) + 8.6
    ax.set_ylim(depth - 0.4, -0.4)
    fig.draw_without_rendering()
    move = ScaledTranslation(mpf.label_edge(fig, axes[0, 1]), 0, fig.dpi_scale_trans)
    title = ax.set_title("(d) Sign numbers")
    title.set_transform(title.get_transform() + move)
    for i, c in enumerate(classes):
        ax.text(0.07, i + 0.5, i + 1, ha="right", va="center_baseline", transform=ax.transData + move)
        ax.text(0.11, i + 0.5, mpf.short(table[c]["english"]) + (" *" if table[c]["red_flag"] == "yes" else ""), va="center_baseline", transform=ax.transData + move)
    for i, line in enumerate(("* sign for an urgent symptom", "Cells: per cent of the clips of the sign shown,", "over held-out signers and seeds.",
                              "Values under 3% are not written.", "Each row adds up to 100.")):
        ax.text(0, len(classes) + 1.0 + i + 0.4 * (i > 0), line, color=mpf.MUTED, va="center_baseline", transform=ax.transData + move)
    scale = ax.inset_axes([0, 1.45 / depth, 0.5, 0.55 / depth], transform=ax.transAxes + move)
    scale.imshow(np.linspace(0, 100, 101)[None], cmap=mpf.SEQUENTIAL, vmin=0, vmax=100, aspect="auto", extent=(0, 100, 0, 1))
    scale.set_xticks([0, 50, 100], ["0", "50", "100% of the clips"])
    scale.set_yticks([])
    scale.tick_params(length=2, colors=mpf.MUTED)
    for side in scale.spines.values():
        side.set_visible(True)
        side.set_color(mpf.GRID)
    mpf.save(fig, out, "fig_confusion_r1")


def fig_shortcuts(out, runs, numbers, submitted, nohands_name="r1_kpt_scr_mh_nohands"):
    """(a) accuracy with none, part or all of the sign; (b) accuracy on clips that the recording
    properties answer correctly and on those they answer wrongly."""
    _, _, _, classes, _ = mpf.ethsl()
    sc = submitted.get("shortcuts", {})
    rec = sc.get("recording_properties_only", {})
    probes = sc.get("inner_validation", {})
    cfg = numbers["configs"]
    bars = [("Guessing", 1 / len(classes), mpf.CHANCE, ""),
            ("Recording properties", rec.get("all of the above"), mpf.CONTRAST, ""),
            ("Recording properties\nthat the sign does not set", rec.get("backdrop, camera placement and body visibility"), mpf.CONTRAST, ""),
            ("Head and shoulders only", probes.get("head_and_shoulders_only"), mpf.CONTRAST, "v"),
            ("Face crop only", probes.get("face_crop_only"), mpf.CONTRAST, "v"),
            ("Keypoints without hands", (cfg.get(nohands_name) or {}).get("top1", {}).get("mean"), mpf.PLAIN, ""),
            ("Keypoint transformer,\nfrom scratch", (cfg.get("r1_kpt_scr_mh") or {}).get("top1", {}).get("mean"), COLOR["r1_kpt_scr_mh"], ""),
            ("Keypoint transformer,\npretrained", (cfg.get("r1_kpt_pre_mh") or {}).get("top1", {}).get("mean"), COLOR["r1_kpt_pre_mh"], "")]
    bars = [b for b in bars if b[1] is not None]
    fig, axes = mpf.panels(1, 2, 3.4, gridspec_kw={"width_ratios": [1.0, 1.0]})
    ax = axes[0]
    for i, b in enumerate(bars):
        ax.barh(i, 100 * b[1], color=b[2], height=0.62, zorder=2, hatch="////" if b[3] else None, edgecolor="white", linewidth=0)
    for i, b in enumerate(bars):
        ax.text(100 * b[1] + 1.5, i, f"{100 * b[1]:.1f}", va="center_baseline", bbox=mpf.BACK)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    mpf.bar_grid(ax, "x")
    ax.set_xlabel("Top-1 accuracy (%)")
    ax.set_title("(a) None, part or all of the sign")
    mpf.legend_below(ax, [Patch(facecolor=mpf.CONTRAST, hatch="////", edgecolor="white", linewidth=0, label="validation signers (submitted analysis)"),
                          Patch(facecolor=mpf.CONTRAST, label="held-out signers")], ncol=1)
    ax = axes[1]
    order = [n for n, _, _ in MODELS if n in runs and "shortcut_strata_all" in (cfg.get(n) or {})]
    for i, name in enumerate(order):
        s = cfg[name]["shortcut_strata_all"]
        right, wrong = 100 * s["shortcut_right"], 100 * s["shortcut_wrong"]
        ax.plot([wrong, right], [i, i], color=mpf.GRID, linewidth=2.2, zorder=2, solid_capstyle="butt")
        ax.scatter([right], [i], s=24, color=COLOR[name], edgecolor=mpf.INK, linewidth=0.5, zorder=4, marker="o")
        ax.scatter([wrong], [i], s=26, color="white", edgecolor=COLOR[name], linewidth=1.3, zorder=4, marker="o")
    ax.set_yticks(range(len(order)), [LABEL[n].replace("\n", " ") for n in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(60, 101)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Top-1 accuracy on held-out signers (%)")
    ax.set_title("(b) By what the recording suggests")
    if order:
        s = cfg[order[0]]["shortcut_strata_all"]
        mpf.legend_below(ax, [
            Line2D([], [], linestyle="none", marker="o", markersize=4.6, color=mpf.MUTED, markeredgecolor=mpf.INK, markeredgewidth=0.5,
                   label=f"clips whose recording properties point to the right sign ({s['n_right']})"),
            Line2D([], [], linestyle="none", marker="o", markersize=4.8, color="white", markeredgecolor=mpf.MUTED, markeredgewidth=1.3,
                   label=f"clips whose recording properties point to a wrong sign ({s['n_wrong']})")], ncol=1)
    mpf.save(fig, out, "fig_shortcuts_r1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--submitted", required=True)
    ap.add_argument("--tag", default="r1")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mpf.style()
    numbers = json.loads(Path(args.numbers).read_text())
    submitted = json.loads(Path(args.submitted).read_text())
    runs = load_all(args.tag)
    fig_results(out, runs, numbers)
    show = [(n, t) for n, t in (("r1_kpt_pre_mh", "(a) Keypoint transformer, pretrained"), ("r1_slgcn_mh", "(b) SL-GCN"),
                                 ("r1_convbigru_mh", "(c) Conv2D+BiGRU")) if n in runs]
    if len(show) == 3:
        fig_confusion(out, runs, show)
    fig_shortcuts(out, runs, numbers, submitted)


if __name__ == "__main__":
    main()
