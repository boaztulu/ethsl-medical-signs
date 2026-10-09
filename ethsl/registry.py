"""Run registry: which runs may touch the outer test signers, and a log of every time one did.

With five signers, each of them is a test signer in some fold. A configuration chosen
after looking at outer-test results is therefore chosen on the test set. The guard is
procedural: development uses inner validation signers only, a run is written to
`metadata/registered_runs.json` before its outer-test evaluation, and every outer-test
evaluation is appended to `runs/outer_test_log.jsonl`, so the paper can state how many
there were. A run is identified by train.run_identity: recipe, code, clips and classes.
"""
import json
from datetime import datetime, timezone

from . import paths

REGISTERED = paths.METADATA / "registered_runs.json"
OUTER_LOG = paths.RUNS / "outer_test_log.jsonl"


def registered():
    if not REGISTERED.exists():
        return {}
    with open(REGISTERED, encoding="utf-8") as f:
        return json.load(f)


def register(identity, note):
    table = registered()
    table[identity["id"]] = {"name": identity["name"], "dataset": identity["dataset"], "code": identity["code"],
                             "classes": len(identity["classes"]), "note": note,
                             "registered": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    REGISTERED.parent.mkdir(exist_ok=True)
    with open(REGISTERED, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, ensure_ascii=False)


def require_registered(identity):
    if identity["id"] not in registered():
        raise PermissionError(
            f"run '{identity['name']}' [{identity['id']}] is not registered for outer-test evaluation "
            "(the recipe, the code, the clips or the classes differ from every registered run). "
            "Develop it on the inner folds (--stage inner), then register it with scripts/register_run.py."
        )


def log_outer_test(record):
    OUTER_LOG.parent.mkdir(exist_ok=True)
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with open(OUTER_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
