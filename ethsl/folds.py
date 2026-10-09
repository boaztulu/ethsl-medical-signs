"""Nested leave-one-signer-out folds.

Outer loop: each main signer is the test signer once.
Inner loop: among the remaining signers, each is the validation signer once.

Rules the rest of the code relies on:
  * every choice (architecture, hyper-parameters, epoch count, fusion weights, temperature)
    is made on inner validation signers only. A test signer T is free of the choice only in
    the inner folds of T's own outer fold, so when several candidate configurations are
    compared, the candidate for outer fold T is picked from that fold's inner results alone;
  * the selected setting is refit on all development signers and the outer test signer is
    scored once per registered configuration;
  * probe signers are never in any training or validation set.
"""


def nested_loso(main_signers):
    plan = []
    for test in main_signers:
        dev = [s for s in main_signers if s != test]
        inner = [{"val": v, "train": [s for s in dev if s != v]} for v in dev]
        plan.append({"test": test, "dev": dev, "inner": inner})
    return plan


def select(rows, signers, classes=None):
    """Usable manifest rows signed by `signers` (and, optionally, restricted to `classes`)."""
    signers = set(signers)
    keep = [r for r in rows if r["usable"] and r["signer_id"] in signers]
    if classes is not None:
        classes = set(classes)
        keep = [r for r in keep if r["class_idx"] in classes]
    return keep


def complete_classes(rows, main_signers, min_clips=1):
    """Classes for which every main signer has at least `min_clips` usable clips.

    Leave-one-signer-out is only defined on these: a class missing from a held-out signer
    cannot be tested, and one missing from the training signers cannot be learned.
    """
    count = {}
    for r in rows:
        if r["usable"] and r["signer_id"] in main_signers:
            count[(r["class_idx"], r["signer_id"])] = count.get((r["class_idx"], r["signer_id"]), 0) + 1
    classes = sorted({c for c, _ in count})
    return [c for c in classes if all(count.get((c, s), 0) >= min_clips for s in main_signers)]


def check_clips_disjoint(train_rows, eval_rows, probe_signers=()):
    """Raise if a clip is on both sides of a split or a probe signer is trained on."""
    shared = {r["clip_id"] for r in train_rows} & {r["clip_id"] for r in eval_rows}
    if shared:
        raise ValueError(f"split leak: {len(shared)} clips are in both the training and the evaluation set")
    probes = {r["signer_id"] for r in train_rows} & set(probe_signers)
    if probes:
        raise ValueError(f"probe signers {sorted(probes)} must not be used for training")


def check_disjoint(train_rows, eval_rows, probe_signers=()):
    """Raise if a signer or a clip appears on both sides of a split."""
    shared = {r["signer_id"] for r in train_rows} & {r["signer_id"] for r in eval_rows}
    if shared:
        raise ValueError(f"split leak: signers {sorted(shared)} are in both the training and the evaluation set")
    check_clips_disjoint(train_rows, eval_rows, probe_signers)
