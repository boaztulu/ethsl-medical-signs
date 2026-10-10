"""Checks on the parts of the pipeline where a silent mistake would invalidate results."""
import numpy as np
import pytest

from ethsl import data, folds, keypoints, metrics, sampling, train

MAIN, PROBE = (0, 1, 2, 3, 4), (5,)


def rows(signers=(0, 1, 2, 3, 4, 5), classes=3, clips=2):
    out, n = [], 0
    for s in signers:
        for c in range(classes):
            for _ in range(clips):
                out.append({"clip_id": str(n), "signer_id": s, "class_idx": c, "usable": 1})
                n += 1
    return out


def test_nested_folds_never_mix_signers():
    all_rows = rows()
    plan = folds.nested_loso(MAIN)
    assert sorted(f["test"] for f in plan) == list(MAIN)
    for f in plan:
        assert f["test"] not in f["dev"] and len(f["dev"]) == 4
        assert sorted(i["val"] for i in f["inner"]) == sorted(f["dev"])
        for i in f["inner"]:
            assert f["test"] not in i["train"] and i["val"] not in i["train"] and len(i["train"]) == 3
            folds.check_disjoint(folds.select(all_rows, i["train"]), folds.select(all_rows, [i["val"]]), PROBE)


def test_leak_is_caught():
    all_rows = rows()
    with pytest.raises(ValueError):
        folds.check_disjoint(folds.select(all_rows, [0, 1]), folds.select(all_rows, [1]), PROBE)
    with pytest.raises(ValueError):  # the probe signer may not be trained on
        folds.check_disjoint(folds.select(all_rows, [0, 5]), folds.select(all_rows, [1]), PROBE)
    with pytest.raises(ValueError):  # ... not even in the random-split protocol
        folds.check_clips_disjoint(folds.select(all_rows, [0, 5]), folds.select(all_rows, [1]), PROBE)
    with pytest.raises(ValueError):
        folds.check_clips_disjoint(all_rows[:4], all_rows[3:6])


def test_complete_classes_requires_every_main_signer():
    all_rows = rows()
    missing = [r for r in all_rows if not (r["signer_id"] == 3 and r["class_idx"] == 1)]
    assert folds.complete_classes(all_rows, MAIN) == [0, 1, 2]
    assert folds.complete_classes(missing, MAIN) == [0, 2]


def test_sampling_never_repeats_a_frame():
    """A repeated frame would tell the model how short the clip was."""
    rng = np.random.default_rng(0)
    for n in range(32, 200):
        for r in (None, rng):
            idx = sampling.frame_positions(n, 32, r)
            assert idx.dtype.kind == "i" and len(idx) == 32
            assert idx.min() >= 0 and idx.max() < n and (np.diff(idx) >= 1).all()


def test_short_clips_are_interpolated_not_repeated():
    pos = sampling.frame_positions(20, 32)
    assert pos.dtype.kind == "f" and pos.min() >= 0 and pos.max() <= 19 and (np.diff(pos) >= 0).all()
    ramp = np.arange(20, dtype=np.float32)[:, None]
    out = sampling.take(ramp, pos)
    assert len(np.unique(out.round(4))) > 20            # new in-between values, not copies
    found = np.ones(20, bool)
    found[10] = False
    held = sampling.take(ramp, pos, found)               # never blends a missing frame into a found one
    assert not np.any((held > 9.01) & (held < 10.99))
    assert sampling.take(found, pos).dtype == bool


def fake_landmarks(n, seed=0):
    rng = np.random.default_rng(seed)
    return {"pose": rng.random((n, 33, 4), dtype=np.float32), "face": rng.random((n, 468, 3), dtype=np.float32),
            "lh": rng.random((n, 21, 3), dtype=np.float32), "rh": rng.random((n, 21, 3), dtype=np.float32),
            "present": np.ones((n, 4), bool)}


def fake_rtmw(n, seed=0):
    rng = np.random.default_rng(seed)
    return {"kpts": (rng.random((n, 133, 2), dtype=np.float32) * 1000), "scores": np.full((n, 133), 6.0, np.float32),
            "size": np.array([1920, 1080])}


def test_feature_shapes_do_not_depend_on_clip_length():
    mp, rt = keypoints.kp_tokens("mediapipe_holistic"), keypoints.kp_tokens("rtmw")
    for n in (20, 33, 79, 177):
        lm = fake_landmarks(n)
        assert data.conv_bigru_input(lm).shape == (48, 150, 3)
        assert data.conv_bigru_input(lm, t=32, pad_short=False).shape == (32, 150, 3)
        assert data.gonfa_input(lm).shape == (30, 1662)
        assert mp(lm).shape == (32, keypoints.TOKEN_DIM["mediapipe_holistic"])
        assert rt(fake_rtmw(n)).shape == (32, keypoints.TOKEN_DIM["rtmw"])
    assert len(set(data.FACE75)) == 75


def test_tokens_ignore_camera_distance_and_position():
    lm = fake_landmarks(60)
    moved = {k: v.copy() for k, v in lm.items()}
    for k in ("pose", "face", "lh", "rh"):
        moved[k][..., :2] = moved[k][..., :2] * 0.5 + 0.2   # zoom out and shift the signer
    build = keypoints.kp_tokens("mediapipe_holistic")
    assert np.allclose(build(lm), build(moved), atol=1e-4)


def test_tokens_do_not_carry_framing_cues():
    """Body-point visibility and the hips identify the camera framing, hence the session."""
    lm = fake_landmarks(60)
    changed = {k: v.copy() for k, v in lm.items()}
    changed["pose"][:, :, 3] = 0.0                  # every visibility value
    changed["pose"][:, [23, 24], :3] = 9.0         # the hips
    build = keypoints.kp_tokens("mediapipe_holistic")
    assert np.array_equal(build(lm), build(changed))


def test_missing_hand_is_zeroed_for_both_estimators():
    lm = fake_landmarks(40)
    lm["present"][:, 2] = False
    lm["lh"][:] = 0
    tok = keypoints.kp_tokens("mediapipe_holistic")(lm)
    nb = 2 * len(keypoints.RTMW_BODY)
    assert not tok[:, nb:nb + 42].any() and not tok[:, nb + 84:nb + 126].any() and tok[:, nb + 42:nb + 84].any()
    rt = fake_rtmw(40)
    rt["scores"][:, keypoints.RTMW_LEFT_HAND] = 1.0   # RTMW still outputs coordinates; the low score marks absence
    tok = keypoints.kp_tokens("rtmw")(rt)
    assert not tok[:, nb:nb + 42].any() and tok[:, nb + 42:nb + 84].any()


def test_run_identity_changes_with_clips_classes_and_recipe():
    cfg = {"name": "x", "model": "gonfa_gru", "builder": "gonfa", "optimizer": "adam", "weight_decay": 0.0}
    base = train.run_identity(cfg, "ethsl:v0", ["1", "2"], [0, 1])
    assert base["id"] == train.run_identity({**cfg, "name": "renamed"}, "ethsl:v0", ["2", "1"], [0, 1])["id"]
    assert base["id"] != train.run_identity(cfg, "ethsl:v0", ["1", "2", "3"], [0, 1])["id"]
    assert base["id"] != train.run_identity(cfg, "ethsl:v0", ["1", "2"], [0, 2])["id"]
    assert base["id"] != train.run_identity({**cfg, "lr": 5e-4}, "ethsl:v0", ["1", "2"], [0, 1])["id"]
    with pytest.raises(KeyError):   # Adam with the AdamW default decay would wreck training
        train.resolve({"name": "x", "model": "gonfa_gru", "builder": "gonfa", "optimizer": "adam"})


def test_signer_macro_and_paired_comparison():
    rng = np.random.default_rng(0)
    gloss = {s: np.repeat(np.arange(10), 8) for s in range(5)}
    weak = {s: (rng.random((3, 80)) < 0.5).astype(float) for s in range(5)}
    strong = {s: np.maximum(weak[s], (rng.random((3, 80)) < 0.5).astype(float)) for s in range(5)}
    m = metrics.signer_macro(strong)
    assert set(m["per_signer"]) == set(range(5)) and m["worst_signer"] <= m["signer_macro"]
    lo, hi = metrics.hierarchical_bootstrap(strong, gloss, n_boot=300)
    assert lo < m["signer_macro"] < hi
    cmp = metrics.paired_comparison(strong, weak, gloss, margin=0.03, n_boot=300)
    assert cmp["signers_improved"] == 5 and cmp["passes_margin"] and cmp["ci95"][0] > 0
    same = metrics.paired_comparison(weak, weak, gloss, n_boot=100)
    assert same["mean_diff"] == 0 and not same["passes_margin"]


def test_restricted_accuracy_uses_only_same_group_candidates():
    logits = np.array([[0.1, 0.9, 0.0, 0.0], [0.0, 0.0, 0.2, 0.8]])
    y = np.array([0, 2])
    assert metrics.restricted_accuracy(logits, y, groups=[0, 0, 1, 1]) == 0.0   # rival is in the same group
    assert metrics.restricted_accuracy(logits, y, groups=[0, 1, 0, 1]) == 1.0   # rival is excluded


def test_mirroring_swaps_hands_and_is_its_own_inverse():
    for parts in (keypoints.parts_from_mediapipe(fake_landmarks(40)), keypoints.parts_from_rtmw(fake_rtmw(40))):
        once = keypoints.mirrored(parts)
        twice = keypoints.mirrored(once)
        for k in parts:
            assert np.array_equal(np.asarray(twice[k]), np.asarray(parts[k]))
        assert np.allclose(once["lh"][..., 0], -parts["rh"][..., 0]) and np.array_equal(once["lh_found"], parts["rh_found"])
        # the mirrored left shoulder is the original right shoulder
        assert np.allclose(once["body"][:, 5, 0], -parts["body"][:, 6, 0])
    lm = fake_landmarks(40)
    build = keypoints.kp_tokens("mediapipe_holistic")
    plain, flipped = build(lm), build(lm, mirror=True)
    nb = 2 * len(keypoints.RTMW_BODY)
    # the hand-local (handshape) blocks trade places, mirrored in x
    left_local, right_local = slice(nb + 84, nb + 126), slice(nb + 126, nb + 168)
    assert np.allclose(flipped[:, left_local].reshape(32, 21, 2)[..., 1], plain[:, right_local].reshape(32, 21, 2)[..., 1], atol=1e-5)
    assert np.allclose(flipped[:, left_local].reshape(32, 21, 2)[..., 0], -plain[:, right_local].reshape(32, 21, 2)[..., 0], atol=1e-5)


def test_crop_tokens_mirror_swaps_hands_and_masks_missing_parts():
    rt = fake_rtmw(40)
    rng = np.random.default_rng(1)
    lm = {**rt, "feats": rng.random((40, 3, 384)).astype(np.float16), "feats_flip": rng.random((40, 3, 384)).astype(np.float16)}
    plain = keypoints.crop_tokens(lm)
    assert plain.shape == (32, keypoints.CROP_TOKEN_DIM)
    flipped = keypoints.crop_tokens(lm, mirror=True)
    pos = sampling.frame_positions(40, 32)
    # mirrored left hand = flipped-crop features of the right hand
    assert np.allclose(flipped[:, :384], lm["feats_flip"][pos, 1].astype(np.float32))
    assert np.allclose(plain[:, 384:768], lm["feats"][pos, 1].astype(np.float32))
    lm["scores"][:, keypoints.RTMW_RIGHT_HAND] = 1.0          # right hand not found
    gone = keypoints.crop_tokens(lm)
    assert not gone[:, 384:768].any() and gone[:, :384].any() and not gone[:, -2].any()


def test_outlier_slots_return_out_of_vocabulary_clips_with_the_extra_label():
    build = keypoints.kp_tokens("rtmw")
    inside = [{"clip_id": f"in{i}", "class_idx": i % 3} for i in range(6)]
    outside = [{"clip_id": f"out{i}", "class_idx": 99} for i in range(4)]
    lms = {r["clip_id"]: fake_rtmw(40, seed=i) for i, r in enumerate(inside + outside)}
    base = data.ClipDataset(inside, lms, build, {0: 0, 1: 1, 2: 2}, train=True, seed=0)
    mixed = data.WithOutliers(base, outside, lms, build, n=5, unknown_label=3, seed=0)
    assert len(mixed) == 11
    assert [mixed[i][1] for i in range(6)] == [0, 1, 2, 0, 1, 2]
    assert all(mixed[i][1] == 3 and mixed[i][0].shape == (32, keypoints.TOKEN_DIM["rtmw"]) for i in range(6, 11))


def test_urgency_metrics_separate_wrong_emergency_from_success():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import analyze_errors as analysis
    urgent = [True, True, False, False]            # classes 0 and 1 are urgent
    y = np.array([0, 0, 0, 0, 1, 2, 2, 3])
    pred = np.array([0, 0, 1, 2, 1, 2, 0, 3])      # one urgent -> other urgent, one urgent -> non-urgent, one false alarm
    m = analysis.urgency_metrics(pred, y, urgent)
    assert m["urgent_clips"] == 5
    assert m["exact_recall"] == pytest.approx(3 / 5) and m["wrong_urgent"] == pytest.approx(1 / 5)
    assert m["missed"] == pytest.approx(1 / 5) and m["kept_urgent"] == pytest.approx(4 / 5)
    assert m["false_alarm"] == pytest.approx(1 / 3) and m["precision"] == pytest.approx(4 / 5)
    assert m["exact_recall"] + m["wrong_urgent"] + m["missed"] == pytest.approx(1.0)
    assert m["precision_exact"] == pytest.approx(3 / 5)             # 5 clips called urgent, 3 of them the right class
    groups = ["a", "a", "b", "b"]
    acc = analysis.group_accuracy(pred, y, np.array([0, 0, 0, 0, 1, 1, 1, 1]), groups)
    assert acc["a"][1] == 5 and acc["b"][1] == 3
    assert analysis.error_locality(pred, y, groups) == pytest.approx(1 / 3)   # of 3 errors, one stays in its group
    assert analysis.confusion_pairs(pred, y, top=1)[0][2] == 1
    most, chance = analysis.locality_reference(pred, y, groups)     # every class has one other class in its group
    assert most == pytest.approx(1.0) and chance == pytest.approx(1 / 3)
    assert analysis.locality_reference(pred, y, ["a", "a", "b", "c"])[0] == pytest.approx(2 / 3)   # the error on class 2 cannot stay


def test_familiarity_scores_rank_a_new_cluster_below_known_ones():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_openset as ro
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(6, 16)) * 4
    ref_y = np.repeat(np.arange(5), 30)
    ref = centres[ref_y] + rng.normal(size=(150, 16))
    known_y = np.repeat(np.arange(5), 20)
    known = centres[known_y] + rng.normal(size=(100, 16))
    new = centres[5] + rng.normal(size=(40, 16))            # a class the reference set does not contain
    head = centres[:5]                                      # a linear layer that scores each known class
    a = ro.familiarity(known @ head.T, known, ref, ref_y, 5)
    b = ro.familiarity(new @ head.T, new, ref, ref_y, 5)
    assert set(a) == set(ro.SCORES)
    from ethsl import models
    for built, name in ((models.PoseTransformer(3, input_dim=8, dim=16, depth=1, heads=2, frames=4), "head"),
                        (models.ConvBiGRUBaseline(3), "out"), (models.GonfaGRU(3), "head")):
        assert ro.read_layer(built) is getattr(built, name)        # the layer that outputs the classes
    for name in ro.SCORES[3:]:                              # the feature-based scores
        assert ro.auroc(a[name], b[name]) > 0.95, name
    assert ro.auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0 and ro.auroc(np.array([0.0]), np.array([1.0])) == 0.0
    assert ro.auroc(np.array([1.0]), np.array([1.0])) == 0.5        # a tie counts one half, whichever group comes first
    tied = np.round(rng.normal(size=300), 1)
    assert ro.auroc(tied[:200], tied[200:]) + ro.auroc(tied[200:], tied[:200]) == pytest.approx(1.0)

    x = rng.normal(size=(200, 12)) @ rng.normal(size=(12, 12))
    x -= x.mean(axis=0)
    lw = pytest.importorskip("sklearn.covariance")
    assert np.allclose(ro.shrunk_covariance(x), lw.ledoit_wolf(x, assume_centered=True)[0], atol=1e-8)
    assert np.all(np.linalg.eigvalsh(ro.shrunk_covariance(np.ones((5, 3)) * rng.normal(size=(5, 1)))) > 0)   # rank one, still invertible


def test_signer_count_subsets_are_balanced():
    import itertools
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_signer_count as sc
    seven = set(sc.TRAINABLE)
    assert len(seven) == 7
    for k, subsets in sc.SUBSETS.items():
        assert all(len(set(s)) == k and set(s) <= seven for s in subsets) and len(set(map(frozenset, subsets))) == len(subsets)
        uses = [sum(signer in s for s in subsets) for signer in seven]
        assert len(set(uses)) == 1, (k, uses)                     # every signer trains equally often
    together = lambda k: {sum(a in s and b in s for s in sc.SUBSETS[k]) for a, b in itertools.combinations(seven, 2)}
    assert together(3) == {1} and together(4) == {2}              # every pair of signers shares a subset equally often
