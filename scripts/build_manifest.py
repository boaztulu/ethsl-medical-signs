"""Build metadata/manifest.tsv from the annotations and whatever video is on disk.

    python scripts/build_manifest.py [--workers 8]

Re-run whenever clips are added; the summary printed at the end is the integrity check.
"""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import manifest, paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = manifest.build(args.workers)
    paths.METADATA.mkdir(exist_ok=True)
    out = paths.METADATA / "manifest.tsv"
    manifest.save(rows, out)

    disk = [r for r in rows if r["on_disk"]]
    C = collections.Counter
    per_gloss = C(r["gloss"] for r in disk)
    annotated = C(r["gloss"] for r in rows)
    complete = [g for g in annotated if per_gloss[g] == annotated[g]]
    print(f"annotated clips: {len(rows)} in {len(annotated)} glosses")
    print(f"on disk: {len(disk)} in {len(per_gloss)} glosses; complete glosses: {len(complete)}; usable: {sum(r['usable'] for r in rows)}")
    print("on disk by signer:", dict(sorted(C(r["signer_id"] for r in disk).items())))
    print("backdrop (derived):", dict(C(r["backdrop"] for r in disk)))
    main = [r for r in disk if r["backdrop"] != "room5"]
    wall = [r["frame_luma"] for r in main if r["backdrop"] == "wall"]
    curtain = [r["frame_luma"] for r in main if r["backdrop"] == "curtain"]
    if wall and curtain:
        print(f"brightness gap: curtain max {max(curtain):.1f} | threshold {manifest.FRAME_LUMA_THRESHOLD} | wall min {min(wall):.1f}")
    unsure = [r["clip_id"] for r in main if r["backdrop_check"]]
    print(f"backdrop needs a human look: {len(unsure)} clips", " ".join(unsure))
    bad = [r for r in disk if r["variation_mismatch"]]
    print(f"variation_id disagrees with the derived backdrop: {len(bad)} clips ->", " ".join(sorted((r["clip_id"] for r in bad), key=int)))
    dups = [(r["clip_id"], r["dup_of"]) for r in disk if r["dup_of"]]
    print("same-take duplicates:", dups)
    print("export sittings:", len({r["export_sitting"] for r in disk if r["export_sitting"] != ""}),
          "on dates", sorted({r["export_date"] for r in disk if r["export_date"]}))
    odd = [r["clip_id"] for r in disk if (r["width"], r["height"]) != (1920, 1080) or abs(float(r["fps"]) - 30) > 0.01]
    print("clips that are not 1920x1080 at 30 fps:", odd)
    print("wrote", out)


if __name__ == "__main__":
    main()
