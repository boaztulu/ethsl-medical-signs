"""The datasets the pipeline can run on, each with its own signer roles."""
from dataclasses import dataclass
from pathlib import Path

from . import paths


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    manifest: Path
    video_root: Path
    features: Path
    main_signers: tuple     # signers that rotate through training, validation and test
    probe_signers: tuple    # signers that are never trained on


ETHSL = DatasetSpec("ethsl", paths.METADATA / "manifest.tsv", paths.DATASET, paths.FEATURES,
                    paths.MAIN_SIGNERS, paths.PROBE_SIGNERS)

_AUTSL = paths.ROOT / "external" / "autsl"
# For the few-signer simulation the training signers of each draw are passed explicitly;
# `main_signers` lists the seven who recorded enough clips per sign to be drawn from.
AUTSL = DatasetSpec("autsl", _AUTSL / "manifest.tsv", _AUTSL, _AUTSL / "features", (0, 1, 2, 7, 8, 12, 13), ())

_WLASL = paths.ROOT / "external" / "wlasl"
# American Sign Language, 2,000 glosses from web video. Used only to pretrain encoders: its
# own split is not signer-independent, so it has no signer roles here.
WLASL = DatasetSpec("wlasl", _WLASL / "manifest.tsv", _WLASL, _WLASL / "features", (), ())

_ASLCITIZEN = paths.ROOT / "external" / "aslcitizen"
# American Sign Language, 2,731 signs, 52 signers filmed on webcams. A second pretraining
# source; only its train and validation signers are used.
ASLCITIZEN = DatasetSpec("aslcitizen", _ASLCITIZEN / "manifest.tsv", _ASLCITIZEN, _ASLCITIZEN / "features", (), ())

BY_NAME = {d.name: d for d in (ETHSL, AUTSL, WLASL, ASLCITIZEN)}
