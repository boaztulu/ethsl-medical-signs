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
