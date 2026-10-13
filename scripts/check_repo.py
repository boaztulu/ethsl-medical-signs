"""Refuse to commit anything that is not code.

    python scripts/check_repo.py          checks what is staged (this is what the pre-commit hook runs)
    python scripts/check_repo.py --all    checks every tracked file (this is what the CI job runs)

The content examined is what Git holds in its index, not the copy on disk. A file passes only if
  * its type is on the allow-list below (source, configuration, job scripts, documentation,
    the web app's page files);
  * it is a regular file (no symbolic links) of at most 300 kB;
  * its path and its content are plain ASCII (dataset annotations are not);
  * it contains nothing shaped like a credential, an e-mail address or an absolute path into
    a home or storage area;
  * neither its path nor its content contains a string listed in .private-patterns, one per
    line. That file is deliberately not tracked: put there whatever must not leave the
    machine (user names, account names, storage locations). Without it this rule is skipped
    and the script says so.
Three pictures are allowed by name: docs/webapp.png, a screenshot of the web app, and two
animations of it, docs/webapp_clip_test.gif and docs/webapp_full_test.gif. Their content
cannot be checked here, so whoever replaces one must look at it first: they may show drawings
of keypoints and numbers, never a frame of a recording.
"""
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_SUFFIXES = {".py", ".yaml", ".yml", ".sh", ".sbatch", ".md", ".html", ".js", ".css"}
ALLOWED_FILES = {".gitignore", "LICENSE", "hooks/pre-commit"}
PICTURES = {"docs/webapp.png": 1_500_000, "docs/webapp_clip_test.gif": 2_000_000,
            "docs/webapp_full_test.gif": 1_000_000}     # the only binary files, by exact name, with their size limits
MAX_BYTES = 300_000
CREDENTIAL = re.compile(
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{30,}|"
    r"sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,}|xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|://[^/\s:@]+:[^/\s@]+@")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
STORAGE = re.compile("|".join(re.escape("/" + area + "/") for area in ("home", "blue", "orange", "scratch", "Users"))
                     + "|file:" + "//")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def allowed_type(name):
    path = PurePosixPath(name)
    return name in ALLOWED_FILES or name in PICTURES or path.suffix in ALLOWED_SUFFIXES or (
        path.parent.as_posix() == "env" and path.name.startswith("requirements-") and path.suffix == ".txt")


def main():
    every = "--all" in sys.argv
    listing = git("ls-files", "-z") if every else git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMRT")
    names = [n for n in listing.decode("utf-8", "surrogateescape").split("\0") if n]
    private_file = ROOT / ".private-patterns"
    private = [p.strip().lower() for p in private_file.read_text().splitlines() if p.strip()] if private_file.exists() else None
    problems = []
    for name in names:
        shown = name.encode("utf-8", "surrogateescape").decode("ascii", "backslashreplace")
        if not name.isascii():
            problems.append(f"{shown}: path is not plain ASCII")
            continue
        if not allowed_type(name):
            problems.append(f"{shown}: not a code, configuration or documentation file type")
        mode = git("ls-files", "-s", "--", name).split()[0].decode()
        if mode not in ("100644", "100755"):
            problems.append(f"{shown}: not a regular file (mode {mode})")
            continue
        blob = git("show", ":" + name)
        if name in PICTURES:
            magic = (b"GIF87a", b"GIF89a") if name.endswith(".gif") else (b"\x89PNG\r\n\x1a\n",)
            if not blob.startswith(magic) or len(blob) > PICTURES[name]:
                problems.append(f"{shown}: not a {'GIF' if name.endswith('.gif') else 'PNG'} picture of at most {PICTURES[name]} bytes")
            continue
        if len(blob) > MAX_BYTES:
            problems.append(f"{shown}: {len(blob)} bytes is too large for a code file")
        try:
            text = blob.decode("ascii")
        except UnicodeDecodeError:
            problems.append(f"{shown}: content is not plain ASCII text")
            continue
        for label, pattern in (("a credential", CREDENTIAL), ("an e-mail address", EMAIL), ("a home or storage path", STORAGE)):
            if pattern.search(text):
                problems.append(f"{shown}: contains something that looks like {label}")
        haystack = (name + "\n" + text).lower()
        problems += [f"{shown}: contains a private string (entry {i + 1} of .private-patterns)"
                     for i, p in enumerate(private or []) if p in haystack]
    if private is None:
        print("note: no .private-patterns file here, so site-specific strings (user names, account names) were not checked")
    if problems:
        print("Not committing:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"repository check passed ({len(names)} files)")


if __name__ == "__main__":
    main()
