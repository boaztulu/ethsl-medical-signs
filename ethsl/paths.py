"""Project locations. Everything else imports paths from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset"
ANNOT_CSV = DATASET / "CSVNEW.csv"
SPLIT_JSON = DATASET / "signer_exclusive_split.json"

METADATA = ROOT / "metadata"
FEATURES = ROOT / "features"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"

# Signers 0-4 are the main signers and rotate through training, validation and test.
# Signer 5 is a separate probe and is never trained on.
MAIN_SIGNERS = (0, 1, 2, 3, 4)
PROBE_SIGNERS = (5,)
