# Analysis plan of the first revision

Written on 2026-12-07, before any evaluation of the revision on held-out signers, and
committed together with the code version that every revision run uses. Nothing below is
changed after the first held-out result of the revision is known; any departure is listed
at the end of this file with its reason.

## Why the analysis is repeated

The reviewers asked for (1) a comparison in which every model reads the same keypoints
with the same augmentation and every seed is completed, (2) a clean ablation of
pretraining, mirroring and head movement on the Ethiopian data, (3) stronger baselines
(SPOTER, a graph network of the ST-GCN/SL-GCN family, and the hybrid design of
Rajalakshmi et al.), (4) a test on the sixth signer, recorded in another room, (5)
same-session accuracy as a co-primary result, and (6) an open-set test on Ethiopian signs.
All results of the revision therefore come from one frozen version of the code, run in
one batch, so that no result of the submitted version is mixed with them.

The five main signers were used for evaluation before (submitted version, run log
`runs/outer_test_log.jsonl`); the revision cannot make them fresh test signers again. The
probe signer (signer 5 in the manifest, the "sixth signer" of the paper) and the clips of
signs outside the evaluated vocabulary have never been scored by any model; they are the
only unseen recordings available, and each is scored once per registered run.

## Data

* Evaluated vocabulary: the 13 classes for which each main signer has at least four usable
  clips (`folds.complete_classes`, min 4), 521 clips of signers 0 to 4. Unchanged.
* Probe signer: signer 5, one take of each of 9 of the 13 signs (the four time
  expressions were not recorded by this signer), plus one clip of a sign outside the
  vocabulary. Recorded in a different room.
* Clips outside the vocabulary: all usable clips of classes that are not evaluated, 22 by
  the main signers (6 signs) and 1 by the probe signer. They are never trained on.

## Common procedure (every configuration of the revision)

Nested leave-one-signer-out over signers 0 to 4, seeds 0, 1 and 2. In each outer fold
the learning rate (from the configuration's `lr_grid`, {1e-3, 3e-4, 1e-4} for the
comparison and the ablations) and the number of epochs (at most 100) are chosen together
on the four inner folds (maximum of the five-epoch moving average of the mean validation
curve; ties go to the larger rate); the model is refitted on the four development signers
and scores the held-out signer once. The refitted model also scores the held-out signer's
clips outside the vocabulary. Earlier recipes on MediaPipe landmarks (as described and
tuned) are rerun unchanged, with all three seeds, as references.

Final stage (sixth-signer test): the same procedure one level up for the seven models of
the comparison on identical inputs; each main signer is the validation signer once, the
model is refitted on all five and scores the probe signer's clips once, per seed.

Random split (signers mixed, five seeds) for the seven models of the comparison, with the
learning rate chosen on the validation clips.

## Configurations

Comparison on identical inputs (RTMW features, 32 x 233, mirrored training clips, head
movement, the same augmentation and training procedure):
`r1_kpt_pre_mh`, `r1_kpt_scr_mh`, `r1_spoter_mh`, `r1_slgcn_mh`, `r1_hybrid_mh`,
`r1_convbigru_mh`, `r1_stackgru_mh`.

Ablation, pretraining x mirroring x head movement (keypoint transformer):
`r1_kpt_scr_plain`, `r1_kpt_scr_m`, `r1_kpt_scr_h`, `r1_kpt_scr_mh`, `r1_kpt_pre_plain`,
`r1_kpt_pre_m`, `r1_kpt_pre_h`, `r1_kpt_pre_mh`. The pretrained corners start from
encoders pretrained on WLASL, ASL Citizen and AUTSL with the same representation as the
fine-tuning (`configs/pretrain_wlasl_aslc_autsl_kp_s_{plain,m,h,hm}.yaml`).

Representation ablation (from `r1_kpt_scr_mh`): `r1_kpt_scr_mh_noshape`,
`r1_kpt_scr_mh_nomouth`, `r1_kpt_scr_mh_nohands`.

References: `conv_bigru_as_described`, `conv_bigru_tuned`, `gonfa_gru_tuned`.

## Outcomes and how they are reported

* Primary: top-1 accuracy on held-out signers, mean over the five signers of per-signer
  accuracy (seeds averaged within a signer), with the five values and a 95% t interval
  over them, described as descriptive.
* Co-primary: same-session accuracy, the same measure with the candidate answers
  restricted to the signs of the true sign's recording session (clips of the sign that is
  alone in its session are left out), with its chance level.
* Secondary: top-3, macro-F1, accuracy on mirrored test clips, random-split accuracy and
  its excess over held-out accuracy, urgent-sign handling with exact (Clopper-Pearson)
  95% intervals computed on the distinct clips, the open-set measures below, and the
  sixth-signer result.
* Open set on Ethiopian signs: AUROC of the highest class probability (known clips of the
  held-out signer against that signer's clips outside the vocabulary), and, at thresholds
  set in each outer fold to accept 95%, 90% and 80% of the training signers' out-of-fold
  clips, the share of known clips accepted, the accuracy on them, and the share of unknown
  clips declined, with the threshold values.
* Comparisons between models: per-signer differences (all five), their mean and range and
  the number of signers better or worse. No decision rule and no significance test; with
  five signers every comparison is descriptive.
* Shortcut check: model accuracy on the clips whose recording properties alone point to
  the right sign and on those where they point to a wrong one, and how often a model error
  repeats the wrong answer of the recording properties.
* Repeatability: one outer fold per configuration is trained again after the batch; the
  stored predictions must be reproduced.

## Departures

1. 2026-12-07, about 14:00 (no outcome changed, no choice made). The processor partitions of
   the cluster were full, and 132 fold tasks of the transformer configurations had waited for
   more than an hour without starting. The tasks that had not started were cancelled and
   submitted again, unchanged, to graphics cards (the job script sets deterministic kernels);
   the tasks that had started on processors were kept. The device is recorded in each job
   log. The same applies to the final-stage and random-split runs of the keypoint
   transformers and SPOTER. Every run had been registered before; none had been scored.
2. 2026-12-07, about 17:50 (no outcome changed, no choice made). The three pretrained corners
   of the ablation (`r1_kpt_pre_plain`, `r1_kpt_pre_m`, `r1_kpt_pre_h`) can only be registered
   once their encoders have been pretrained, which finished after the main batch. They are
   registered before any of their evaluations and run on graphics cards of one type (B200)
   from the start, as the pending transformer folds were after departure 1, so that the
   repeat of one fold of each corner runs on the same kind of device as the original.
