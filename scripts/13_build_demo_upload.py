"""Build a website upload sample from real AMLSim research transactions.

Takes a few seed-0 *test* accounts (never train/validation), plus every
transaction within two hops so their features and neighbourhoods are complete
enough for the browser models. Writes:
  transactions.csv  - sourceNodeId,targetNodeId,value,time (upload this)
  nodes.csv         - nodeid of every account in the sample (optional upload)
  answer_key.csv    - labels, split and archived E1 scores (presenter only)

Usage: .venv/bin/python scripts/13_build_demo_upload.py docs/demo_data
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aml_insight.data.split import stratified_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/20K_fanin200cycle200"
PRED = ROOT / "app/assets/research/E1-S2-seed0/predictions.csv"
# Seed-0 test accounts used in the slides (cases 767 / 2828 / 3774 / 12385, SHAP 12600).
FOCUS = [767, 2828, 3774, 12385, 12600]


def main(out: Path) -> None:
    nodes = pd.read_csv(RAW / "nodes.csv")
    tx = pd.read_csv(RAW / "transactions.csv")
    split = stratified_split(nodes.nodeid.values, nodes.isFraud.values, 0)
    pred = pd.read_csv(PRED)
    if set(split["test"]) != set(pred.nodeid):
        raise SystemExit("Recomputed seed-0 test split does not match the E1 archive")
    test = set(split["test"])
    missing = [a for a in FOCUS if a not in test]
    if missing:
        raise SystemExit(f"Focus accounts not in seed-0 test split: {missing}")

    def touching(ids):
        return tx[tx.sourceNodeId.isin(ids) | tx.targetNodeId.isin(ids)]

    one_hop = touching(FOCUS)
    hop_ids = set(one_hop.sourceNodeId) | set(one_hop.targetNodeId)
    sample = touching(hop_ids).sort_values(["time", "sourceNodeId", "targetNodeId"])
    accounts = sorted(set(sample.sourceNodeId) | set(sample.targetNodeId))

    out.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out / "transactions.csv", index=False)
    pd.DataFrame({"nodeid": accounts}).to_csv(out / "nodes.csv", index=False)

    part = {i: name for name, ids in split.items() for i in ids}
    key = nodes[nodes.nodeid.isin(accounts)][["nodeid", "isFraud"]].copy()
    key["split_seed0"] = key.nodeid.map(part)
    key["focus_case"] = key.nodeid.isin(FOCUS)
    key = key.merge(pred[["nodeid", "xgboost_score", "graphsage_score"]], on="nodeid", how="left")
    key = key.rename(columns={"xgboost_score": "e1_xgboost_score", "graphsage_score": "e1_graphsage_score"})
    key.sort_values(["focus_case", "nodeid"], ascending=[False, True]).to_csv(out / "answer_key.csv", index=False)

    print(f"transactions={len(sample)} accounts={len(accounts)} steps={sample.time.min()}-{sample.time.max()}")
    print(key.split_seed0.value_counts().to_dict(), "fraud:", int(key.isFraud.sum()))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "docs/demo_data"))
