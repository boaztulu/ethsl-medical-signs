# Development history

Entries are appended, never rewritten. Each names the commits of the work it describes; the
commit of an entry itself is named in the next entry.

## 1. Before this file (October 2026)

The pipeline was written and run between 7 and 14 October 2026 (commits 36731c6 to 4cd6cad on
`main`): manifest and recording-property checks, RTMW and MediaPipe keypoints, nested
leave-one-signer-out with a run registry and an outer-test log, the two earlier baselines,
the keypoint transformer with pretraining on WLASL, ASL Citizen and AUTSL, the four-signer
AUTSL benchmark, the open-set and signer-count studies, the web app, and the figures of the
submitted manuscript. The manuscript was submitted to Informatics in Medicine Unlocked on
14 October 2026 and received a major revision (reviews of 21 October and 3 December 2026).

## 2. 2026-12-07, revision 1: frozen analysis for the reviewers (branch `dev`)

- What changed:
  - Six further networks read the same keypoint features as the keypoint transformer
    (`ethsl/models.py`): SPOTER, the SL-GCN joint stream on a 73-node skeleton of the
    features, a keypoint version of the hybrid design of Rajalakshmi et al. (multi-cue atrous
    convolutions, cue attention, autoencoder bottleneck, attention BiLSTM), and the
    Conv2D+BiGRU and stacked GRU of the earlier EthSL studies on the same features.
  - The learning rate is chosen with the epoch count on the inner folds (`lr_grid`,
    `experiment.run_fold`, `train.select_lr_and_epochs`).
  - A `final` stage refits on all five main signers and scores the sixth signer once
    (`scripts/run_nested_loso.py --stage final`).
  - Every refitted model scores the test signer's clips of signs outside the vocabulary
    (open-set test on Ethiopian signs).
  - Hand-shape ablation switch (`keypoints.tokens(hand_shape=False)`), auxiliary loss hook,
    deterministic GPU settings, repeat runs (`--repeat`, `scripts/compare_repeats.py`),
    `scripts/register_many.py`, `scripts/revision_report.py`, array and GPU job scripts,
    the pretraining configurations of the ablation and the revision configurations
    (`configs/r1_*.yaml`).
  - `REVISION_PLAN.md`: the analysis plan, written before any held-out evaluation of the
    revision.
- Why: the reviewers asked for like-for-like baselines with all seeds, a clean ablation of
  pretraining, mirroring and head movement, SPOTER and ST-GCN/SL-GCN, the hybrid design, a
  test on the sixth signer, same-session accuracy as a co-primary result and an open-set
  test on EthSL.
- Commits: ef66a0a (pretraining configurations of the ablation), 6c19a89 (everything else;
  tag `r1-frozen`, code hash fccb8c7014b4).
- Tests: 41 tests pass (`tests/test_revision_models.py` added). A development check on the
  inner folds of outer fold 0 (no held-out signer scored) trained all five new architectures
  (inner validation 0.77 to 0.95).
- Impact: all revision runs (tag `r1`) were registered under code fccb8c7014b4 before their
  first evaluation and submitted in one batch on 2026-12-07.
- Remaining: three pretrained corners of the ablation wait for their encoders; revision
  report, figures, manuscript, public release.

## 3. 2026-12-07, revision 1: results, figures and the public code (branch `dev`)

- What changed:
  - The revision batch (tag `r1`) was scored once: the seven networks on identical inputs, the
    ablations, the sixth signer, the open-set test and the random split. Tables and numbers
    come from `scripts/revision_report.py`, figures from `scripts/make_revision_figures.py`
    (53cac4b, 3313b55). Departure 1 of the analysis plan (pending processor folds moved to
    graphics cards) is recorded in `REVISION_PLAN.md`.
  - MIT licence and a README for the public release (ad7864e, 61f7b67); the public copy of
    the code carries the GitHub no-reply address in its history and has no data.
  - Figures in the serif of the manuscript with all lettering at 8 pt or more, the frames
    figure as a PDF at full resolution, the revised title in the README (1afaacb).
  - Departure 2 (2b45bc7): the three pretrained corners of the ablation, whose encoders
    finished pretraining after the batch, were registered under code fccb8c7014b4 before
    their first evaluation and run on B200 graphics cards; their configurations are b0c07cc.
- Why: the reviewers' requests (clean ablation, frozen and logged analysis, repeatability) and
  the owner's requests (revised title, figures in the font of the paper, code public, data on
  request).
- Tests and checks: the 45 corner folds and the repeat of one fold per corner ran on
  2026-12-07/08; all 19 repeated folds reproduce their stored logits exactly
  (`scripts/compare_repeats.py`). The outer-test log has 603 entries (285 leave-one-signer-out
  and 19 repeats in the revision).
- Impact: averaged over mirroring and head movement, pretraining raised top-1 accuracy by
  1.2 points (per-signer differences -6.4 to +9.1), AUROC for unknown signs 0.98 against 0.92,
  accuracy on mirrored clips without mirrored training 91.2% against 39.4%, median epochs 35
  against 83; mirroring -0.6 points on clips as recorded, head movement no effect above 0.5.
- Remaining: the interpreter's and the clinician's answers on the labels; submission of the
  revision by 2026-12-28.
