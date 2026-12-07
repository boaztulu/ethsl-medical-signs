# Ethiopian medical sign language recognition

Code for a study on recognising isolated Ethiopian Sign Language (EthSL) signs used in
medical consultations, evaluated on signers the model has never seen, for the article
"Towards Reliable Medical Sign Language Recognition in Low-Resource Settings: Signer
Generalization, Cross-Lingual Transfer Learning, and Open-Set Evaluation" (Jimma University).

This repository contains code only. Video data, annotations, extracted features, results
and model weights are not part of it, and the dataset is not public: the signers consented
to the use of the recordings for research and to the publication of frames with covered
faces only. Requests for the data for research can be made to the corresponding author.

## The analysis of the article

Every result of the revised article comes from the code at tag `r1-frozen`, run with the
configurations `configs/r1_*.yaml` (the comparison of seven networks on identical inputs, the
ablations) and the reference recipes `configs/conv_bigru_*.yaml` and `configs/gonfa_gru_tuned.yaml`.
The analysis plan, `REVISION_PLAN.md`, was committed together with that code before any of its
results was computed; its last section lists the one departure from it. The history of the
changes is in `DEVELOPMENT_HISTORY.md`. Tables and figures are written from the stored
predictions by `scripts/revision_report.py` and `scripts/make_revision_figures.py`.

## Layout

Outputs are written next to the repository, into the parent of wherever it is cloned, so
clone it into a project folder of its own:

```
mkdir project && git clone <url> project/code
```

```
project/
  code/        this repository
  dataset/     clips in one folder per gloss, CSVNEW.csv, signer_exclusive_split.json
  metadata/    clip manifest and run registry        (generated)
  features/    cached keypoints and crop features    (generated)
  runs/        predictions and results               (generated)
  external/    public datasets and pretrained encoders (downloaded / generated)
  logs/        job logs
```

`CSVNEW.csv` has one row per clip with the columns `video_id, signer_id, variation_id, gloss`;
the clip is expected at `dataset/<gloss>/<video_id>`.

| Path | Contents |
|---|---|
| `ethsl/` | Library: manifest, frame sampling, keypoint and crop features, models, training, folds, metrics, run registry |
| `scripts/` | Command-line entry points: manifests, feature extraction, training protocols, summaries |
| `configs/` | One YAML file per model configuration |
| `slurm/` | Job scripts; site settings go in `slurm/site.sh` (copy `slurm/site.example.sh`) |
| `env/` | Environment definitions and `create_envs.sh` |
| `hooks/`, `.github/` | The commit check, as a Git hook and as a CI job |
| `tests/` | Tests of the split logic, sampling, features, metrics and model definitions |

## Setup

Needs Linux and conda with mamba. Run from the `code` folder:

```
git config core.hooksPath hooks            # turn on the commit check for this clone
cp slurm/site.example.sh slurm/site.sh     # then edit it
source slurm/site.sh
mkdir -p ../logs                           # SLURM does not create the log folder
bash -l env/create_envs.sh                 # builds the `ethsl` and `ethsl-mp` environments
PYTHONNOUSERSITE=1 $ETHSL_PYTHON -m pytest -q tests
```

Two interpreters are used: `$ETHSL_MP_PYTHON` for `scripts/extract_mediapipe.py`, and
`$ETHSL_PYTHON` for everything else. Job scripts in `slurm/` are submitted from the `code`
folder after `source slurm/site.sh`.

## Pipeline

1. `scripts/build_manifest.py` writes `metadata/manifest.tsv`: one row per annotated clip,
   with its signer, recording condition, duplicate status and a derived backdrop label.
2. Feature extraction, cached per clip. The pose and image models must be fetched once on a
   machine with internet access (`scripts/extract_rtmw.py --download-only`,
   `scripts/extract_crops_dino.py --download-only`); the jobs themselves run offline.
   `scripts/extract_rtmw.py` and `scripts/extract_mediapipe.py` write whole-body keypoints;
   `scripts/extract_crops_dino.py` writes hand-crop features and needs the RTMW keypoints first.
3. `scripts/shortcut_baselines.py` measures how well the gloss can be predicted from
   properties of the recording alone (clip length, backdrop, camera placement).
4. `scripts/run_nested_loso.py` runs nested leave-one-signer-out for one configuration.
   `--stage inner` uses validation signers only; `--stage confirm` also scores the held-out
   signer and requires the run to be registered with `scripts/register_run.py` first.
   Every use of a test signer is logged. `scripts/run_random_split.py` runs a random split
   of the same clips, to measure how much mixing signers inflates accuracy.
5. `scripts/run_fewsigner.py` runs the same procedure on a public benchmark (AUTSL) cut
   down to four training signers and tested on unseen signers. Methods are developed there,
   because with five signers every choice tuned on the target data is tuned on its test
   signers. `scripts/autsl_manifest.py` prepares it; its docstring gives the expected layout
   under `external/`. `scripts/run_autsl_standard.py` scores a finished configuration on
   AUTSL's standard protocol (all classes, official split), whose test signers the
   simulation never loads. `scripts/run_openset.py` withholds a tenth of the classes from
   training and measures whether clips of those classes are declined; it stores every clip's
   outputs and features, and its `--report` compares several ways of scoring how familiar a
   clip looks (class probability, distance to class centres or to training clips).
   `scripts/run_signer_count.py` repeats that test with two to seven training signers, at a
   fixed number of clips per signer and at a fixed total number of clips. A configuration with
   an `outliers` entry trains one extra output, "not in the vocabulary", on signs from other
   sign-language datasets.
6. `scripts/pretrain_pose.py` pretrains a keypoint encoder on other sign-language datasets
   (prepared by `scripts/wlasl_manifest.py` and `scripts/aslcitizen_manifest.py`). It prints
   the name of the encoder file it saved; put that name into `init_from` of a fine-tuning
   configuration. The `init_from` values in `configs/` name encoders that are not distributed
   with this repository.
7. `scripts/summarize.py`, `scripts/summarize_fewsigner.py`, `scripts/fuse_fewsigner.py`
   and `scripts/inner_report.py` report results. `scripts/analyze_errors.py` breaks the
   errors down by sign type and clinical domain and reports how urgent symptoms are handled;
   it needs a table of class attributes, `metadata/glosses.tsv`, which is not distributed.

## Figures of the paper

`scripts/make_paper_figures.py --out <folder>` (`slurm/paper_figures.sbatch`) draws the
charts of the paper from the stored predictions and writes each number the paper quotes to
`numbers.json` next to the figures. It trains nothing, and its drawings of signers are
keypoints only. All charts share one palette and one type scale and are drawn at the print
width of the paper.

`scripts/make_frame_figure.py --out <folder>` writes the one figure that shows frames of the
recordings, with every face covered by an opaque block. Its output belongs in the manuscript
only and must not be added to this repository; publishing it needs the written consent of
the people shown.

## Web app

`webapp/server.py` serves one page for trying the trained models:

- a table of every model's accuracy on signers it was not trained on;
- a test of any single clip, answered by each model's copy that never saw that clip's
  signer, next to a drawing of the keypoints the models receive;
- the full held-out test of a model, run on request, with its confusion matrix;
- an upload form for your own video of one sign.

Testing single clips: the drawing plays the keypoints that the keypoint models receive, and
the table gives each model's answer for a signer it was not trained on.

![Three clips tested in the web app](docs/webapp_clip_test.gif)

The full held-out test of one model, run on request:

![A full held-out test in the web app](docs/webapp_full_test.gif)

The whole page after a full held-out test:

![The web app after a full held-out test](docs/webapp.png)

The pictures and animations show drawings of keypoints and numbers, no frame of a
recording. Their numbers are preliminary: 13 of the 100 signs, five signers.

To use it:

1. Save the models. The pipeline keeps predictions, not weights, so
   `scripts/export_serving.py --config configs/<name>.yaml` trains the fold models of a
   finished, registered run again and stores them (`slurm/export_serving.sbatch` does this
   as a job). It reports whether each saved model repeats the stored run exactly.
2. Start the server: `python webapp/server.py` on your own machine, or
   `sbatch slurm/webapp.sbatch` on a cluster.
3. Open the address the server writes to `logs/webapp_address.txt`. The address contains an
   access token, because the page can show the recordings; the file is readable only by you.
   On a cluster the file also gives the SSH tunnel command to run on your own computer
   first. Open the address in a browser only: on a shared machine other users can see the
   arguments of running programs, so never paste it into a command there.

Two options are useful when the page is shown to other people: `--no-video` never serves
the recordings (the page then has keypoint drawings only), and `--minutes N` makes the server
stop by itself, for example `sbatch --time=01:10:00 slurm/webapp.sbatch --minutes 60`.

`webapp/share.py` (`slurm/webapp_share.sbatch`) puts the page behind a public link for a
limited time, one hour by default, through the relay that Gradio's share links use. It
always runs with `--no-video`, keeps the access token in the link, and writes the link to
`logs/webapp_share_link.txt`, readable only by you. Whoever has the link can use the page
until the time is up, so do not publish it, and check first that your machine allows such
tunnels.

Everything is the standard library plus what the pipeline already needs; the page loads
nothing from other sites.

## Evaluation rules built into the code

- The unit of inference is the signer. The primary number is the mean of per-signer accuracy,
  always shown with the per-signer values.
- Frame sampling never repeats a frame and never pads, so a model cannot read clip length.
- Keypoint features leave out body-point visibility and the hips, which identify camera framing.
- The two earlier baselines are reproduced as described and are the exceptions to the two
  rules above: one pads short clips, and both read raw coordinates including visibility.
- A result is stored under an identity built from the recipe, the code version and the exact
  clips and classes; results from different identities are never mixed.

## What may be committed

`scripts/check_repo.py` accepts only source, configuration, job-script and documentation
files, in plain ASCII, without credentials, e-mail addresses or storage paths, and without
any string listed in an untracked `.private-patterns` file (create one with the user names
and account names of your site, one per line). It runs before each commit once
`git config core.hooksPath hooks` has been set, and on every push as a CI job. `.gitignore`
ignores everything that is not on the same allow-list.

## Third-party data and models

Public datasets (AUTSL, WLASL, ASL Citizen) and pretrained models (RTMW, MediaPipe, DINOv2)
are obtained by the user under their own licences, several of which allow research use only.

## Licence

MIT (see `LICENSE`). The public datasets and pretrained models named above keep their own
licences.
