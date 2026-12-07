"""Frames of the recordings for the paper, with every face covered.

    python scripts/make_frame_figure.py --out <figures folder> [--signs ...] [--position 0.5]

Writes fig_frames.jpg: for four signs, one frame of a recording above the keypoints that the
models receive for that frame. The head of the signer is covered by an opaque block before
anything is written, and no uncovered frame is ever saved. The block is the union of two
estimates (the face keypoints, and a box placed above the shoulders), so that a frame in
which the face was not found is covered as well.

Publishing these pictures needs the written consent of the people shown; a covered face does
not replace it. The pictures belong in the manuscript only, never in this repository.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import data, datasets, folds, manifest, paths  # noqa: E402

WIDTH = 6.38                      # inches: the text width of the manuscript
INK, SECONDARY, RIGHT, LEFT, FACE, COVER = "#1F2933", "#52606D", "#2C5F8A", "#D9730D", "#9AA5B1", "#3E4C59"
SIGNS = ("Thursday", "my heart", "cough mixed", "my back hurts")
BODY_EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
HEAD_POINTS = [0, 1, 2, 3, 4] + list(range(23, 91))      # nose, eyes, ears and the 68 face keypoints


def head_box(points, scores, shape):
    """Box that covers the whole head in one frame, in pixels (x0, y0, x1, y1)."""
    boxes = []
    seen = scores[HEAD_POINTS] >= 2.0
    if seen.sum() >= 5:
        p = points[HEAD_POINTS][seen]
        w, h = np.ptp(p[:, 0]), np.ptp(p[:, 1])
        side = max(w, h)
        boxes.append((p[:, 0].min() - 0.55 * side, p[:, 1].min() - 0.85 * side, p[:, 0].max() + 0.55 * side, p[:, 1].max() + 0.40 * side))
    left, right = points[5], points[6]
    width = abs(left[0] - right[0])
    cx, top = (left[0] + right[0]) / 2, min(left[1], right[1])
    boxes.append((cx - 0.48 * width, top - 1.02 * width, cx + 0.48 * width, top - 0.10 * width))
    b = np.array(boxes)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    return int(max(0, x0)), int(max(0, y0)), int(min(shape[1], x1)), int(min(shape[0], y1))


def read_frame(path, index):
    video = cv2.VideoCapture(str(path))
    video.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = video.read()
    video.release()
    if not ok:
        raise SystemExit(f"frame {index} of {path.name} could not be read")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def draw_keypoints(ax, points, scores, view):
    for a, b in BODY_EDGES:
        if scores[a] >= 3.0 and scores[b] >= 3.0:
            ax.plot([points[a, 0], points[b, 0]], [points[a, 1], points[b, 1]], color=INK, linewidth=1.8, solid_capstyle="round")
    for start, wrist, color in ((91, 9, LEFT), (112, 10, RIGHT)):
        if scores[start:start + 21].mean() < 3.5:
            continue
        if scores[wrist] >= 3.0:
            ax.plot([points[wrist, 0], points[start, 0]], [points[wrist, 1], points[start, 1]], color=INK, linewidth=1.8)
        for a, b in HAND_EDGES:
            ax.plot([points[start + a, 0], points[start + b, 0]], [points[start + a, 1], points[start + b, 1]], color=color, linewidth=1.0)
    mouth = points[71:91][scores[71:91] >= 3.0]
    if len(mouth) >= 8:
        ax.plot(mouth[:, 0], mouth[:, 1], color=FACE, linewidth=0.7)
    head = points[[0, 1, 2, 3, 4]][scores[[0, 1, 2, 3, 4]] >= 3.0]
    if len(head) >= 3:
        centre, radius = head.mean(axis=0), 0.75 * np.ptp(head[:, 0])
        ax.add_patch(plt.Circle(centre, radius, fill=False, color=FACE, linewidth=0.8))
    ax.set_xlim(view[0], view[2])
    ax.set_ylim(view[3], view[1])
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder that receives fig_frames.jpg (the manuscript's figures folder)")
    ap.add_argument("--signs", nargs="*", default=list(SIGNS), help="beginnings of the English names of the signs to show")
    ap.add_argument("--position", type=float, default=0.5, help="where in the clip the frame is taken (0 to 1)")
    args = ap.parse_args()
    for name in ("Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"):   # the serif of the manuscript (Times)
        if any(f.name == name for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["pdf.fonttype"] = 42
    spec = datasets.ETHSL
    rows_all = manifest.load(spec.manifest)
    classes = folds.complete_classes(rows_all, spec.main_signers, 4)
    rows = folds.select(rows_all, spec.main_signers, classes)
    with open(paths.METADATA / "glosses.tsv", encoding="utf-8", newline="") as f:
        table = {int(r["index"]): r for r in csv.DictReader(f, delimiter="\t")}
    picks = []
    for k, start in enumerate(args.signs):
        c = next(c for c in classes if table[c]["english"].startswith(start))
        signer = spec.main_signers[k % len(spec.main_signers)]            # a different signer for each sign
        clip = sorted((r for r in rows if r["class_idx"] == c and r["signer_id"] == signer), key=lambda r: r["clip_id"])[0]
        picks.append((table[c]["english"].split(" (")[0], clip))
    landmarks = data.load_landmarks([r for _, r in picks], spec.features / "rtmw")
    fig, axes = plt.subplots(2, len(picks), figsize=(WIDTH, 3.5), gridspec_kw={"hspace": 0.04, "wspace": 0.05,
                             "left": 0.045, "right": 0.995, "top": 0.93, "bottom": 0.065})
    for j, (name, clip) in enumerate(picks):
        lm = landmarks[clip["clip_id"]]
        index = int(args.position * (len(lm["kpts"]) - 1))
        points, scores = lm["kpts"][index], lm["scores"][index]
        frame = read_frame(paths.DATASET / clip["rel_path"], index)
        x0, y0, x1, y1 = head_box(points, scores, frame.shape)
        frame[y0:y1, x0:x1] = tuple(int(COVER[i:i + 2], 16) for i in (1, 3, 5))       # opaque: nothing of the face remains
        upper = [i for i in range(133) if not 11 <= i < 23]
        seen = lm["kpts"][:, upper][lm["scores"][:, upper] >= 3.0]
        cx, cy = (seen[:, 0].min() + seen[:, 0].max()) / 2, (min(seen[:, 1].min(), y0) + seen[:, 1].max()) / 2
        half = 0.56 * max(np.ptp(seen[:, 0]), seen[:, 1].max() - min(seen[:, 1].min(), y0))
        half = min(half, frame.shape[0] / 2, frame.shape[1] / 2)
        cx = min(max(cx, half), frame.shape[1] - half)                   # keep the view inside the frame
        cy = min(max(cy, half), frame.shape[0] - half)
        view = (cx - half, cy - half, cx + half, cy + half)
        ax = axes[0, j]
        # only the visible part of the frame is embedded, at its full resolution
        xa, xb = int(max(0, np.floor(view[0]))), int(min(frame.shape[1], np.ceil(view[2])))
        ya, yb = int(max(0, np.floor(view[1]))), int(min(frame.shape[0], np.ceil(view[3])))
        ax.imshow(frame[ya:yb, xa:xb], extent=(xa - 0.5, xb - 0.5, yb - 0.5, ya - 0.5), interpolation="none")
        ax.set_xlim(view[0], view[2])
        ax.set_ylim(view[3], view[1])
        ax.axis("off")
        ax.set_title(name, fontsize=9, fontweight="bold", color=INK, pad=4)
        draw_keypoints(axes[1, j], points, scores, view)
    for row, label in ((0, "Recording, face covered"), (1, "Keypoints given to the model")):
        box = axes[row, 0].get_position()
        fig.text(0.012, (box.y0 + box.y1) / 2, label, rotation=90, va="center", ha="center", fontsize=8, color=SECONDARY)
    renderer = fig.canvas.get_renderer()
    x = 0.045
    for text, colour in (("Hands in the drawings:", SECONDARY), ("signer's right hand", RIGHT), ("signer's left hand", LEFT)):
        t = fig.text(x, 0.012, text, color=colour, fontsize=8, ha="left", va="bottom")
        x += t.get_window_extent(renderer=renderer).width / fig.bbox.width + 0.025    # the next entry starts after this one
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_frames.pdf", dpi=400)
    print("wrote fig_frames.pdf; check by eye that every face is fully covered before using it")


if __name__ == "__main__":
    main()
