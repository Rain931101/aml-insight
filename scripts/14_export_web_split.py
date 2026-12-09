"""Export the seed-0 account split for the website's built-in research data.

The browser model (2026-11-23, S2, seed 0) was trained with the same
stratified_split(seed=0) as E1. The website uses this file to mark each
ranked account as train / validation / test and to show test labels only.

Usage: .venv/bin/python scripts/14_export_web_split.py website/explore/analyze/research-split.json
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aml_insight.data.split import stratified_split

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / "data/raw/20K_fanin200cycle200/nodes.csv"
PRED = ROOT / "app/assets/research/E1-S2-seed0/predictions.csv"


def main(out: Path) -> None:
    nodes = pd.read_csv(NODES)
    split = stratified_split(nodes.nodeid.values, nodes.isFraud.values, 0)
    pred = pd.read_csv(PRED)
    if set(split["test"]) != set(pred.nodeid):
        raise SystemExit("Recomputed seed-0 test split does not match the E1 archive")
    label = dict(zip(nodes.nodeid, nodes.isFraud, strict=True))
    payload = {
        "dataset": "20K_fanin200cycle200",
        "seed": 0,
        "method": "src/aml_insight/data/split.py stratified_split(seed=0)：train/validation/test = 60/20/20",
        "nodes_sha256": hashlib.sha256(NODES.read_bytes()).hexdigest(),
        "verified_against": "app/assets/research/E1-S2-seed0/predictions.csv（test 帳戶完全一致）",
        "label_scope": "只公開 test 帳戶的 isFraud；train 與 validation 帳戶不附標籤。",
        "counts": {k: len(v) for k, v in split.items()},
        "validation": [int(i) for i in split["validation"]],
        "test": [int(i) for i in split["test"]],
        "test_positive": [int(i) for i in split["test"] if label[i] == 1],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(out, payload["counts"], "test positives:", len(payload["test_positive"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
